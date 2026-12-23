import Foundation

// ---------------------------------------------------------------------------
// Local loopback-only MLX RSI bridge backend (activated only when
// SKYFALL_MLX_URL=http://127.0.0.1:<port> is explicitly set).
// Rejects any non-loopback host to preserve Skyfall's local-only invariant.
// ---------------------------------------------------------------------------

public final class MlxBridgeModel: Model, @unchecked Sendable {
    public let name: String = "mlx-rsi-fused"
    public private(set) var loadMs: Double = 0.0

    private let baseURL: URL
    private let session: URLSession
    private let callLock = NSLock()
    private var _callCount = 0

    public var recordedCallCount: Int { callLock.withLock { _callCount } }
    public func resetRecordedCallCount() { callLock.withLock { _callCount = 0 } }
    private func bumpCall() { callLock.withLock { _callCount += 1 } }

    public init(urlString: String) throws {
        guard let url = URL(string: urlString),
              let host = url.host?.lowercased(),
              host == "127.0.0.1" || host == "localhost" || host == "::1"
        else {
            throw SkyfallError("SKYFALL_MLX_URL must be a local loopback address (127.0.0.1/localhost)")
        }
        self.baseURL = url
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 60
        cfg.timeoutIntervalForResource = 60
        self.session = URLSession(configuration: cfg)
    }

    private func post(_ path: String, payload: [String: Any]) throws -> [String: Any] {
        var req = URLRequest(url: baseURL.appendingPathComponent(path))
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try JSONSerialization.data(withJSONObject: payload)

        let sema = DispatchSemaphore(value: 0)
        final class Box: @unchecked Sendable {
            var data: Data?
            var error: Error?
            var status: Int = 0
        }
        let box = Box()
        session.dataTask(with: req) { data, resp, err in
            box.data = data
            box.error = err
            box.status = (resp as? HTTPURLResponse)?.statusCode ?? 0
            sema.signal()
        }.resume()
        sema.wait()

        if let err = box.error { throw SkyfallError("MLX bridge error: \(err)") }
        guard box.status == 200, let data = box.data,
              let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        else {
            let msg = box.data.flatMap { String(data: $0, encoding: .utf8) } ?? "status \(box.status)"
            throw SkyfallError("MLX bridge HTTP \(box.status): \(msg)")
        }
        return obj
    }

    public func ensureReady() throws -> Double {
        let req = URLRequest(url: baseURL.appendingPathComponent("health"))
        let sema = DispatchSemaphore(value: 0)
        final class Box: @unchecked Sendable { var data: Data?; var error: Error? }
        let box = Box()
        session.dataTask(with: req) { data, _, err in
            box.data = data
            box.error = err
            sema.signal()
        }.resume()
        sema.wait()
        if let err = box.error { throw SkyfallError("MLX bridge unavailable: \(err)") }
        if let data = box.data,
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let ms = obj["load_ms"] as? Double
        {
            loadMs = ms
        }
        return loadMs
    }

    private func serializeElements(_ elements: [ModelElement]) -> [[String: String]] {
        elements.map { ["role": $0.role, "label": $0.label] }
    }

    public func prepare(_ elements: [ModelElement]) throws -> Double {
        let obj = try post("prepare", payload: ["elements": serializeElements(elements), "slot": "base"])
        return obj["prefill_ms"] as? Double ?? 0.0
    }

    public func prepareShuffled(_ elements: [ModelElement]) throws -> Double {
        let shuffled = shuffledModelElements(elements)
        let obj = try post("prepare", payload: ["elements": serializeElements(shuffled), "slot": "shuffled"])
        return obj["prefill_ms"] as? Double ?? 0.0
    }

    public func decide(_ elements: [ModelElement], task: String, shortlist: Int?) throws -> ModelDecision {
        let obj = try post("decide", payload: [
            "elements": serializeElements(elements),
            "task": task,
            "slot": "base",
        ])
        let reused = obj["reused_fused"] as? Bool ?? false
        if !reused { bumpCall() }
        let idx = obj["index"] as? Int
        let p = obj["p"] as? Double ?? 0.0
        return ModelDecision(
            index: idx,
            p: p,
            prefillMs: obj["prefill_ms"] as? Double ?? 0.0,
            decideMs: obj["decide_ms"] as? Double ?? 0.0
        )
    }

    public func decideShuffled(_ elements: [ModelElement], task: String, shortlist: Int?) throws -> ModelDecision {
        bumpCall()
        let permutation = shufflePermutation(elements)
        let shuffled = permutation.map { elements[$0] }
        let obj = try post("decide", payload: [
            "elements": serializeElements(shuffled),
            "task": task,
            "slot": "shuffled",
        ])
        let shufIdx = obj["index"] as? Int
        let mapped = shufIdx.flatMap { $0 < permutation.count ? permutation[$0] : nil }
        return ModelDecision(
            index: mapped,
            p: obj["p"] as? Double ?? 0.0,
            prefillMs: obj["prefill_ms"] as? Double ?? 0.0,
            decideMs: obj["decide_ms"] as? Double ?? 0.0
        )
    }

    public func decideShortcuts(_ elements: [ModelElement], task: String, shortlist: Int?) throws -> ModelDecision {
        bumpCall()
        let obj = try post("decide", payload: [
            "elements": serializeElements(elements),
            "task": task,
            "slot": "shortcut",
        ])
        return ModelDecision(
            index: obj["index"] as? Int,
            p: obj["p"] as? Double ?? 0.0,
            prefillMs: obj["prefill_ms"] as? Double ?? 0.0,
            decideMs: obj["decide_ms"] as? Double ?? 0.0
        )
    }

    public func prepareRouter(appName: String?, summary: String) throws -> Double {
        let obj = try post("prepare_router", payload: [
            "app_name": appName ?? "",
            "summary": summary,
        ])
        return obj["prefill_ms"] as? Double ?? 0.0
    }

    public func route(_ task: String) throws -> RouteDecision {
        bumpCall()
        let obj = try post("fused_route", payload: ["task": task])
        let routeStr = obj["route"] as? String ?? ""
        return RouteDecision(
            route: Route(rawValue: routeStr),
            p: obj["p"] as? Double ?? 0.0,
            prefillMs: obj["prefill_ms"] as? Double ?? 0.0,
            routeMs: obj["route_ms"] as? Double ?? 0.0
        )
    }

    public func generate(_ prompt: String, maxTokens: Int) throws -> String {
        try generate(prompt, maxTokens: maxTokens, progress: nil)
    }

    public func generate(_ prompt: String, maxTokens: Int, progress: ReplyProgress?) throws -> String {
        bumpCall()
        let obj = try post("generate", payload: ["prompt": prompt, "max_tokens": maxTokens])
        let text = obj["text"] as? String ?? ""
        if !text.isEmpty { progress?(text) }
        return text
    }

    public func ground(image: URL, target: String) throws -> GroundPoint {
        throw SkyfallError("MLX text bridge does not serve VLM vision grounding")
    }

    public func answer(image: URL, question: String) throws -> AnswerResult {
        throw SkyfallError("MLX text bridge does not serve VLM vision answers")
    }

    public func answer(image: URL, question: String, progress: ReplyProgress?) throws -> AnswerResult {
        throw SkyfallError("MLX text bridge does not serve VLM vision answers")
    }

    public func verify(label: String, role: String, task: String) throws -> VerifyResult {
        bumpCall()
        let obj = try post("verify", payload: ["label": label, "role": role, "task": task])
        let text = obj["text"] as? String ?? "no"
        let pYes = obj["p_yes"] as? Double ?? 0.0
        let ms = obj["ms"] as? Double ?? 0.0
        return VerifyResult(text: text, pYes: pYes, firstTokenMs: ms, totalMs: ms)
    }
}
