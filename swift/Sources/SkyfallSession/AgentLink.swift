import Darwin
import Foundation

// ---------------------------------------------------------------------------
// AgentLink — how a coding agent's process reaches the running app
//
// The agent starts `Skyfall --mcp` (AgentRelay). For each tool call that
// process opens a Unix socket to the app, writes one line and reads one line
// back. Closing the connection early means: stop. One more connection, `connect`,
// stays open as long as the agent runs, so that the person can see who is there;
// the system closes it even when the agent is killed. Only the app has the
// permissions, the models and the person's settings, so all decisions are
// made there; the relay cannot allow anything.
// ---------------------------------------------------------------------------

/// One step inside a `batch` call.
public struct AgentBatchStep: Codable, Sendable, Equatable {
    public var action: String
    public var app: String?
    public var url: String?
    public var id: String?
    public var x: Double?
    public var y: Double?
    public var label: String?
    public var text: String?
    public var submit: Bool?
    public var replace: Bool?
    public var keys: String?
    public var direction: String?
    public var amount: Int?
    public var find: String?

    public init(
        action: String, app: String? = nil, url: String? = nil, id: String? = nil,
        x: Double? = nil, y: Double? = nil, label: String? = nil, text: String? = nil,
        submit: Bool? = nil, replace: Bool? = nil, keys: String? = nil, direction: String? = nil,
        amount: Int? = nil, find: String? = nil
    ) {
        self.action = action
        self.app = app
        self.url = url
        self.id = id
        self.x = x
        self.y = y
        self.label = label
        self.text = text
        self.submit = submit
        self.replace = replace
        self.keys = keys
        self.direction = direction
        self.amount = amount
        self.find = find
    }
}

/// One tool call, as it goes over the socket.
public struct AgentCall: Codable, Sendable, Equatable {
    /// `connect` is the relay's own and no tool an agent can call.
    public enum Tool: String, Codable, Sendable {
        case look, click, clickPoint = "click_point", type, press, scroll, drag, open, batch, screenshot, stop, connect
    }

    public var tool: Tool
    /// What the agent calls itself. Shown to the person; proves nothing.
    public var client: String
    public var app: String?
    /// The control to click, type in or scroll, as `look` named it.
    public var id: String?
    /// Normalized x coordinate (0 left to 1 right) for `click_point`.
    public var x: Double?
    /// Normalized y coordinate (0 top to 1 bottom) for `click_point`.
    public var y: Double?
    /// Optional human-readable description for `click_point`.
    public var label: String?
    public var text: String?
    /// Press Return after the text.
    public var submit: Bool?
    /// Select all before typing to replace existing text.
    public var replace: Bool?
    public var keys: String?
    public var direction: String?
    public var amount: Int?
    public var url: String?
    /// Lines to draw: points as [x, y] from 0 to 1 across the control.
    public var lines: [[[Double]]]?
    /// Only the parts of the window that say this.
    public var find: String?
    /// Overlay `[eXX]` control id badges on `screenshot`.
    public var annotated: Bool?
    /// Sequential steps for `batch`.
    public var steps: [AgentBatchStep]?
    /// Whether `batch` should also `look` at the front window after all steps finish.
    public var lookAfter: Bool?
    /// Optional `find` filter for `lookAfter`.
    public var findAfter: String?
    /// The same for all calls of one relay.
    public var session: String?
    /// The folder the agent works in, to tell two of them apart.
    public var folder: String?

    public init(
        tool: Tool, client: String, app: String? = nil, find: String? = nil,
        session: String? = nil, folder: String? = nil
    ) {
        self.tool = tool
        self.client = client
        self.app = app
        self.find = find
        self.session = session
        self.folder = folder
    }

    /// Fit to show: one short line of visible characters.
    public static func shownName(_ name: String) -> String { shown(name) ?? "A coding agent" }

    /// nil when nothing of it can be seen.
    public static func shown(_ name: String) -> String? {
        let clean = name.unicodeScalars.filter { $0.properties.generalCategory != .control && $0.properties.generalCategory != .format }
        let text = String(String.UnicodeScalarView(clean)).trimmingCharacters(in: .whitespaces)
        return text.isEmpty ? nil : String(text.prefix(32))
    }
}

public struct AgentReply: Codable, Sendable, Equatable {
    public var text: String
    public var isError: Bool
    /// A JPEG.
    public var picture: Data?
    /// What was asked for, for the person's list. Stays in the app.
    public var what: String?

    private enum CodingKeys: String, CodingKey { case text, isError, picture }

    public init(_ text: String, isError: Bool = false) {
        self.text = text
        self.isError = isError
    }
}

public enum AgentSocket {
    static let lineLimit = 1 << 18
    /// A reply can carry a picture.
    static let replyLimit = 1 << 23

    public static func defaultURL() -> URL {
        URL(fileURLWithPath: NSHomeDirectory())
            .appendingPathComponent("Library/Application Support/Skyfall/agents.sock")
    }

    static func open() -> Int32? {
        let fd = socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else { return nil }
        // A peer that has gone must be an error here, not the end of the app.
        var on: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, socklen_t(MemoryLayout<Int32>.size))
        _ = fcntl(fd, F_SETFD, FD_CLOEXEC)
        return fd
    }

    /// `call` is bind or connect; false when the path is too long, too.
    static func with(
        _ url: URL, _ call: (UnsafePointer<sockaddr>, socklen_t) -> Int32
    ) -> Bool {
        var address = sockaddr_un()
        address.sun_family = sa_family_t(AF_UNIX)
        let path = Array(url.path.utf8)
        guard path.count < MemoryLayout.size(ofValue: address.sun_path) else { return false }
        withUnsafeMutableBytes(of: &address.sun_path) { $0.copyBytes(from: path) }
        return withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                call($0, socklen_t(MemoryLayout<sockaddr_un>.size)) == 0
            }
        }
    }

    static func write(_ data: Data, to fd: Int32) -> Bool {
        var rest = data[...]
        while !rest.isEmpty {
            let sent = rest.withUnsafeBytes { Darwin.write(fd, $0.baseAddress, $0.count) }
            if sent < 0, errno == EINTR { continue }
            guard sent > 0 else { return false }
            rest = rest.dropFirst(sent)
        }
        return true
    }

    /// Up to the first line break; nil when the peer closed before one.
    static func readLine(from fd: Int32, limit: Int = lineLimit) -> Data? {
        var line = Data()
        var chunk = [UInt8](repeating: 0, count: 16_384)
        while line.count < limit {
            let count = Darwin.read(fd, &chunk, chunk.count)
            if count < 0, errno == EINTR { continue }
            guard count > 0 else { return nil }
            if let end = chunk[..<count].firstIndex(of: 0x0A) { return line + chunk[..<end] }
            line.append(contentsOf: chunk[..<count])
        }
        return nil
    }
}

/// The app's end: answers calls from this user's processes while it is on.
public final class AgentServer: @unchecked Sendable {
    public typealias Handler = @Sendable (AgentCall) async -> AgentReply

    private let url: URL
    private let handler: Handler
    private let lock = NSLock()
    private var listener: Int32?
    private var open: Set<Int32> = []

    public init(url: URL = AgentSocket.defaultURL(), handler: @escaping Handler) {
        self.url = url
        self.handler = handler
    }

    deinit { stop() }

    /// False when the socket could not be made.
    @discardableResult
    public func start() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard listener == nil else { return true }
        try? FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true
        )
        // Left behind by an app that was killed. Never anything but a socket.
        var info = stat()
        if lstat(url.path, &info) == 0 {
            guard info.st_mode & S_IFMT == S_IFSOCK, unlink(url.path) == 0 else { return false }
        }
        guard let fd = AgentSocket.open() else { return false }
        // Nobody can connect before `listen`, so there is no moment in which
        // the socket is open to other users.
        guard AgentSocket.with(url, { bind(fd, $0, $1) }), chmod(url.path, 0o600) == 0, listen(fd, 8) == 0 else {
            close(fd)
            return false
        }
        listener = fd
        Thread.detachNewThread { [weak self] in
            while true {
                let peer = accept(fd, nil, nil)
                if peer < 0 {
                    if errno == EINTR || errno == ECONNABORTED { continue }
                    return
                }
                guard let self else {
                    close(peer)
                    return
                }
                Thread.detachNewThread { self.serve(peer) }
            }
        }
        return true
    }

    /// Ends running calls too: turning agents off is a way to stop them.
    public func stop() {
        lock.lock()
        defer { lock.unlock() }
        guard let fd = listener else { return }
        listener = nil
        unlink(url.path)
        shutdown(fd, SHUT_RDWR)
        close(fd)
        for peer in open { shutdown(peer, SHUT_RDWR) }
    }

    private func serve(_ fd: Int32) {
        defer { close(fd) }
        var on: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, socklen_t(MemoryLayout<Int32>.size))
        var uid = uid_t.max, gid = gid_t.max
        guard getpeereid(fd, &uid, &gid) == 0, uid == getuid(), track(fd, true) else { return }
        defer { _ = track(fd, false) }
        guard let line = AgentSocket.readLine(from: fd),
            let call = try? JSONDecoder().decode(AgentCall.self, from: line)
        else { return }
        let handler = handler
        let work = Task.detached {
            let reply = await handler(call)
            if !Task.isCancelled, var data = try? JSONEncoder().encode(reply) {
                data.append(0x0A)
                _ = AgentSocket.write(data, to: fd)
            }
            // Wakes the read below.
            shutdown(fd, SHUT_RDWR)
        }
        // Nothing more is said: this returns when the agent hangs up, or
        // after the reply.
        _ = AgentSocket.readLine(from: fd)
        work.cancel()
        let done = DispatchSemaphore(value: 0)
        Task.detached {
            await work.value
            done.signal()
        }
        done.wait()
    }

    private func track(_ fd: Int32, _ isOpen: Bool) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        if isOpen {
            guard listener != nil else { return false }
            open.insert(fd)
        } else {
            open.remove(fd)
        }
        return true
    }
}

/// The relay's end: one call over one connection.
public final class AgentConnection: @unchecked Sendable {
    private let lock = NSLock()
    private var fd: Int32?
    private var cancelled = false

    public init() {}

    /// Nil when the app is not there or hung up.
    public func send(_ call: AgentCall, to url: URL) -> AgentReply? {
        guard let socket = AgentSocket.open() else { return nil }
        lock.lock()
        fd = socket
        let stop = cancelled
        lock.unlock()
        defer {
            lock.lock()
            fd = nil
            lock.unlock()
            close(socket)
        }
        guard !stop, AgentSocket.with(url, { connect(socket, $0, $1) }),
            var data = try? JSONEncoder().encode(call)
        else { return nil }
        data.append(0x0A)
        guard AgentSocket.write(data, to: socket), let line = AgentSocket.readLine(from: socket, limit: AgentSocket.replyLimit) else { return nil }
        return try? JSONDecoder().decode(AgentReply.self, from: line)
    }

    public func cancel() {
        lock.lock()
        defer { lock.unlock() }
        cancelled = true
        if let fd { shutdown(fd, SHUT_RDWR) }
    }
}
