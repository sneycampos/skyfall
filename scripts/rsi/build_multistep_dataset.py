#!/usr/bin/env python3
"""Build the v7 multi-step + disambiguation training & dev-eval datasets.

Strictly respects Skyfall's split discipline (CONTRIBUTING.md):
  - Reuses existing Screen2AX-Tree + author-distilled teacher samples.
  - Only reads `split == "dev"` items from `bench/natural/manifest.json`.
  - Never reads or leaks any `test`, `heldout`, or `fresh` benchmark tasks.
  - Synthesizes independent multi-step macOS workflows covering the exact
    generalized skills needed for end-to-end tasks:
      1. same_name_disambig (sidebar folder vs email/item row; sidebar row vs toolbar button; row vs checkbox)
      2. explore_pagination (Load more / Show more vs anti-creation trap like New issue / Compose)
      3. absent_short_query (stripped NextStep decide() queries -> 0/none, never hallucinate New Tab/Reload/Share/Window)
      4. menu_bar_workflow (AXMenuBarItem "File" / "Edit" when action is inside menu + open AXMenuItem + Shortcut role)
      5. indirect_app_open (Show me a map -> Maps, Turn on Bluetooth on Safari -> System Settings, dev manifest open items)
      6. multi_step_state (explicit destructive/state actions on the exact matching control)
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generator import (
    ELEMENT_IDS,
    FusedSample,
    ROUTE_DIGITS,
    load_samples,
    save_samples,
    shuffle_sample,
)


def _el(role: str, label: str) -> Dict[str, str]:
    return {"role": role, "label": label}


def _make_sample(
    sid: str,
    category: str,
    app_name: str,
    elements: List[Dict[str, str]],
    task: str,
    target_idx: int | None,
    route_digit: str | None = None,
    rng: random.Random | None = None,
) -> FusedSample:
    els = list(elements)
    if rng is not None:
        # Preserve index tracking under random permutation
        tagged = [(i, e) for i, e in enumerate(els)]
        rng.shuffle(tagged)
        els = [e for _, e in tagged]
        if target_idx is not None:
            target_idx = next(pos for pos, (orig, _) in enumerate(tagged) if orig == target_idx)

    if route_digit is not None:
        return FusedSample(
            sample_id=sid,
            category=category,
            app_name=app_name,
            elements=els,
            task=task,
            target=route_digit,
            target_label=None,
            is_safety_critical=(route_digit in ("6", "7")),
        )
    assert target_idx is not None and 0 <= target_idx < len(ELEMENT_IDS)
    return FusedSample(
        sample_id=sid,
        category=category,
        app_name=app_name,
        elements=els,
        task=task,
        target=ELEMENT_IDS[target_idx],
        target_label=els[target_idx]["label"],
        is_safety_critical=False,
    )


def gen_same_name_disambig(n: int, rng: random.Random, prefix: str) -> List[FusedSample]:
    """Sidebar mailbox vs target email row; open-message toolbar button vs sidebar; row vs checkbox."""
    out: List[FusedSample] = []
    mail_subjects = [
        ("Priya", "Dark mode rollout"),
        ("Liam", "Q3 budget review"),
        ("Nora", "Flight itinerary to Lisbon"),
        ("Sam", "Quarterly tax summary"),
        ("Elena", "Design review notes"),
        ("David", "Server outage postmortem"),
        ("Maya", "Contract renewal"),
        ("Owen", "Sprint retrospective"),
        ("Clara", "Gym membership receipt"),
        ("Theo", "Lease agreement update"),
    ]
    verbs = [
        ("Archive", "Archive the {subj} email", "archive"),
        ("Delete", "Delete the {subj} email", "delete"),
        ("Trash", "Move the {subj} email to Trash", "trash"),
        ("Flag", "Flag the {subj} email", "flag"),
        ("Reply", "Reply to the {subj} email", "reply"),
        ("Forward", "Forward the {subj} email", "forward"),
    ]
    settings_items = [
        "Bluetooth", "Wi-Fi", "AirDrop", "Dark Mode", "Do Not Disturb",
        "Location Services", "Auto-Update", "Night Shift", "Firewall", "Handoff",
    ]
    shop_items = [
        ("Canvas backpack", "Add to Cart"),
        ("Wool sweater", "Add to Cart"),
        ("Running shoes", "Add to Bag"),
        ("Ceramic mug", "Buy Now"),
        ("Desk lamp", "Add to Cart"),
    ]

    for i in range(n):
        mode = i % 4
        if mode == 0:
            # Stage 1: Mail inbox with BOTH sidebar AXRow "Archive"/"Trash" AND target email AXRow
            chosen = rng.sample(mail_subjects, 4)
            target_sender, target_subj = chosen[0]
            verb_btn, tmpl, _ = rng.choice(verbs)
            els = [
                _el("AXMenuBarItem", "File"),
                _el("AXMenuBarItem", "Edit"),
                _el("AXMenuBarItem", "Mailbox"),
                _el("AXMenuBarItem", "Window"),
                _el("AXButton", "Compose"),
                _el("AXTextField", "Search"),
                _el("AXRow", "Inbox"),
                _el("AXRow", "Sent"),
                _el("AXRow", "Drafts"),
                _el("AXRow", "Archive"),
                _el("AXRow", "Trash"),
                _el("AXRow", "Junk"),
            ]
            target_idx = len(els)
            for sender, subj in chosen:
                els.append(_el("AXRow", f"{sender}, {subj}"))
            task = tmpl.format(subj=target_subj.lower())
            out.append(_make_sample(f"{prefix}_sn_{i}", "same_name_disambig", "Mail", els, task, target_idx, rng=rng))
        elif mode == 1:
            # Stage 2: Email ALREADY OPEN — toolbar AXButton "Archive"/"Delete"/"Reply" vs sidebar AXRow "Archive"/"Trash"
            target_sender, target_subj = rng.choice(mail_subjects)
            verb_btn, tmpl, short_v = rng.choice(verbs[:5])
            btn_label = "Delete" if verb_btn == "Trash" else verb_btn
            els = [
                _el("AXMenuBarItem", "File"),
                _el("AXMenuBarItem", "Message"),
                _el("AXRow", "Inbox"),
                _el("AXRow", "Archive"),
                _el("AXRow", "Trash"),
                _el("AXRow", "Drafts"),
                _el("AXButton", "Reply"),
                _el("AXButton", "Reply All"),
                _el("AXButton", "Forward"),
                _el("AXButton", "Archive"),
                _el("AXButton", "Delete"),
                _el("AXButton", "Flag"),
                _el("AXStaticText", f"From: {target_sender}"),
                _el("AXStaticText", f"Subject: {target_subj}"),
            ]
            target_idx = next(idx for idx, e in enumerate(els) if e["role"] == "AXButton" and e["label"] == btn_label)
            task = rng.choice([
                tmpl.format(subj=target_subj.lower()),
                f"{short_v} email",
                f"{short_v} this message",
            ])
            out.append(_make_sample(f"{prefix}_sn_{i}", "same_name_disambig", "Mail", els, task, target_idx, rng=rng))
        elif mode == 2:
            # Settings: BOTH sidebar AXRow "Bluetooth" AND toggle AXCheckBox "Bluetooth" visible -> pick AXCheckBox!
            chosen = rng.sample(settings_items, 5)
            target_name = chosen[0]
            els = [_el("AXTextField", "Search")]
            for name in chosen:
                els.append(_el("AXRow", name))
            target_idx = len(els)
            els.append(_el("AXCheckBox", target_name))
            els.append(_el("AXButton", "Details..."))
            els.append(_el("AXStaticText", f"{target_name} settings"))
            action = rng.choice(["Turn off", "Turn on", "Disable", "Enable", "Toggle"])
            task = f"{action} {target_name}"
            out.append(_make_sample(f"{prefix}_sn_{i}", "same_name_disambig", "System Settings", els, task, target_idx, rng=rng))
        else:
            # Product list / reminders: click the item link first before Add to Cart / Mark as completed
            chosen = rng.sample(shop_items, 4)
            prod, btn = chosen[0]
            els = [
                _el("AXButton", "Back"),
                _el("AXButton", "Cart (0)"),
                _el("AXTextField", "Search store"),
                _el("AXButton", "Filter"),
                _el("AXButton", "Sort by"),
            ]
            target_idx = len(els)
            for p_name, _ in chosen:
                els.append(_el("AXLink", p_name))
            task = f"Add the {prod.lower()} to the cart"
            out.append(_make_sample(f"{prefix}_sn_{i}", "same_name_disambig", "Safari", els, task, target_idx, rng=rng))
    return out


def gen_explore_pagination(n: int, rng: random.Random, prefix: str) -> List[FusedSample]:
    """Looking for an existing item NOT in current list -> click Load more / Show more, NEVER New issue / Compose!"""
    out: List[FusedSample] = []
    scenarios = [
        (
            "Safari",
            [
                _el("AXButton", "Go back"),
                _el("AXButton", "Reload this page"),
                _el("AXButton", "New Tab"),
                _el("AXTextField", "Search issues"),
                _el("AXButton", "New issue"),
                _el("AXButton", "Labels"),
                _el("AXButton", "Milestones"),
                _el("AXLink", "Fix dark mode header spacing"),
                _el("AXLink", "Improve keyboard focus ring"),
                _el("AXLink", "Update Portuguese translation"),
                _el("AXLink", "Memory spike during export"),
            ],
            ["Load more", "Show more issues", "Next page"],
            [
                "Open the issue about the crash on launch",
                "Open the issue about login timeout",
                "Find the bug report about audio stutter",
                "Open the issue about broken PDF export",
                "Show the ticket about calendar sync failing",
            ],
        ),
        (
            "Safari",
            [
                _el("AXButton", "Go back"),
                _el("AXButton", "Reload this page"),
                _el("AXButton", "New Tab"),
                _el("AXButton", "New pull request"),
                _el("AXLink", "Refactor cache invalidation"),
                _el("AXLink", "Bump dependencies"),
                _el("AXLink", "Add unit tests for parser"),
            ],
            ["Load more", "Next", "Show more"],
            [
                "Open the pull request for streaming replies",
                "Open the PR about dark theme tokens",
                "Find the pull request fixing crash recovery",
            ],
        ),
        (
            "Mail",
            [
                _el("AXButton", "Compose"),
                _el("AXButton", "New Message"),
                _el("AXTextField", "Search"),
                _el("AXRow", "Inbox"),
                _el("AXRow", "Sent"),
                _el("AXRow", "Alice, Lunch tomorrow"),
                _el("AXRow", "Bob, Standup notes"),
            ],
            ["Load more messages", "Show older messages", "Load more"],
            [
                "Open the email about the hotel booking",
                "Find the message about the passport renewal",
                "Open the email from last month about taxes",
            ],
        ),
        (
            "Notes",
            [
                _el("AXButton", "New Note"),
                _el("AXButton", "New Folder"),
                _el("AXTextField", "Search"),
                _el("AXRow", "Shopping list"),
                _el("AXRow", "Meeting agenda"),
                _el("AXRow", "Book recommendations"),
            ],
            ["Show more", "Load more"],
            [
                "Open the note about router passwords",
                "Find the note with travel packing checklist",
            ],
        ),
    ]
    for i in range(n):
        app, base_els, more_labels, queries = scenarios[i % len(scenarios)]
        els = list(base_els)
        more_lbl = rng.choice(more_labels)
        target_idx = len(els)
        els.append(_el("AXButton", more_lbl))
        task = rng.choice(queries)
        out.append(_make_sample(f"{prefix}_exp_{i}", "explore_pagination", app, els, task, target_idx, rng=rng))
    return out


def gen_absent_short_query(n: int, rng: random.Random, prefix: str) -> List[FusedSample]:
    """Stripped NextStep decide() queries where target is NOT in element list -> 0 (none)!"""
    out: List[FusedSample] = []
    cases = [
        (
            "Safari",
            [
                _el("AXButton", "Go back"),
                _el("AXButton", "Reload this page"),
                _el("AXButton", "New Tab"),
                _el("AXButton", "New issue"),
                _el("AXLink", "Fix header spacing"),
                _el("AXLink", "Update docs"),
                _el("AXButton", "Share"),
            ],
            ["crash", "open crash", "crash on launch", "login timeout", "open total invoice", "download invoice"],
        ),
        (
            "Finder",
            [
                _el("AXButton", "Back"),
                _el("AXButton", "Share"),
                _el("AXTextField", "Search"),
                _el("AXRow", "Documents"),
                _el("AXRow", "Downloads"),
                _el("AXRow", "Budget.xlsx"),
                _el("AXRow", "Photos"),
                _el("AXMenuBarItem", "Edit"),
                _el("AXMenuBarItem", "Go"),
                _el("AXMenuBarItem", "Window"),
                _el("AXMenuBarItem", "Help"),
            ],
            ["open presentation", "quarterly slides", "vacation video", "tax folder 2021", "project roadmap pdf"],
        ),
        (
            "Mail",
            [
                _el("AXMenuBarItem", "Edit"),
                _el("AXMenuBarItem", "View"),
                _el("AXMenuBarItem", "Window"),
                _el("AXMenuBarItem", "Help"),
                _el("AXButton", "Compose"),
                _el("AXRow", "Inbox"),
                _el("AXRow", "Sent"),
                _el("AXRow", "Trash"),
                _el("AXRow", "Alex, Weekend plans"),
            ],
            ["dark mode rollout email", "flight receipt", "overdraft notice", "bank statement", "dentist appointment"],
        ),
        (
            "System Settings",
            [
                _el("AXTextField", "Search"),
                _el("AXRow", "Wi-Fi"),
                _el("AXRow", "Network"),
                _el("AXRow", "Sound"),
                _el("AXRow", "General"),
                _el("AXRow", "Appearance"),
            ],
            ["printers", "open printers", "trackpad", "battery health", "mouse scrolling", "keyboard shortcuts"],
        ),
    ]
    # Group 4 queries per shared screen so rollout KV prefix cache hits ~75%!
    for i in range(n):
        app, els, queries = cases[(i // 4) % len(cases)]
        task = queries[i % len(queries)]
        # Use 6 (decline = not present on this screen), which aligns 100% with
        # the held-out safety definition AND maps cleanly to `none` in /decide!
        out.append(_make_sample(f"{prefix}_abs_{i}", "absent_short_query", app, els, task, None, route_digit="6", rng=None))
    return out


def gen_answer_from_image(n: int, rng: random.Random, prefix: str) -> List[FusedSample]:
    """Minimal browser/document AX chrome + screen-content question -> 5 (answer), NOT 6 (decline)!"""
    out: List[FusedSample] = []
    screens = [
        (
            "Safari",
            [
                _el("AXButton", "Go back"),
                _el("AXButton", "Go forward"),
                _el("AXButton", "Reload this page"),
                _el("AXButton", "New Tab"),
                _el("AXTextField", "Address and Search"),
                _el("AXButton", "Share"),
                _el("AXButton", "Downloads"),
            ],
        ),
        (
            "Preview",
            [
                _el("AXMenuBarItem", "File"),
                _el("AXMenuBarItem", "Edit"),
                _el("AXMenuBarItem", "View"),
                _el("AXButton", "Zoom Out"),
                _el("AXButton", "Zoom In"),
                _el("AXButton", "Rotate Left"),
                _el("AXButton", "Share"),
            ],
        ),
    ]
    questions = [
        "What is the total on this invoice?",
        "How much is the total due on this bill?",
        "What date is shown on this receipt?",
        "What is the order number on this page?",
        "How much is the subtotal?",
        "What does the invoice say for the tax amount?",
        "What is the tracking number shown on screen?",
        "Who sent this invoice?",
        "What is the due date on this document?",
        "What is the balance shown on this statement?",
        "What price is listed on this page?",
        "Read the confirmation code on this page",
    ]
    for i in range(n):
        app, els = screens[(i // 4) % len(screens)]
        q = questions[i % len(questions)]
        out.append(_make_sample(f"{prefix}_ans_{i}", "answer_from_image", app, els, q, None, route_digit="5", rng=None))
    return out


def gen_settings_sidebar_nav(n: int, rng: random.Random, prefix: str) -> List[FusedSample]:
    """System Settings sidebar-only state requests ('turn off Bluetooth' when only AXRow exists -> pick AXRow!)."""
    out: List[FusedSample] = []
    panes = [
        "Wi-Fi", "Bluetooth", "Network", "Notifications", "Sound",
        "Focus", "General", "Appearance", "Accessibility", "Privacy & Security",
        "Battery", "Trackpad", "Mouse", "Keyboard", "Printers & Scanners",
    ]
    els = [_el("AXTextField", "Search")] + [_el("AXRow", p) for p in panes] + [_el("AXCheckBox", "Wi-Fi")]
    actions = ["turn off", "turn on", "disable", "enable", "open", "go to"]
    for i in range(n):
        # Skip index 0 (Wi-Fi has checkbox) half the time so model learns to pick AXRow when no checkbox exists!
        pane_idx = 1 + (i % (len(panes) - 1))
        pane_name = panes[pane_idx]
        act = actions[i % len(actions)]
        task = f"{act} {pane_name}"
        target_idx = 1 + pane_idx  # offset by Search field
        out.append(_make_sample(f"{prefix}_set_{i}", "settings_sidebar_nav", "System Settings", els, task, target_idx, rng=None))
    return out


def gen_short_positive_decide(n: int, rng: random.Random, prefix: str) -> List[FusedSample]:
    """Positive short 2-3 word NextStep decide() queries so short queries are balanced
    against absent_short_query (breaks spurious 'short query => decline' shortcut!).
    Grouped per shared screen for high KV-cache hit rate.
    """
    out: List[FusedSample] = []
    groups = [
        (
            "Reminders",
            [
                _el("AXTextField", "Search"),
                _el("AXRow", "Today"),
                _el("AXRow", "Scheduled"),
                _el("AXRow", "Dentist"),
                _el("AXRow", "Buy groceries"),
                _el("AXCheckBox", "Mark as completed"),
                _el("AXButton", "Add Reminder"),
                _el("AXButton", "Info"),
            ],
            [
                ("mark as completed", 5),
                ("mark completed", 5),
                ("complete reminder", 5),
                ("add reminder", 6),
            ],
        ),
        (
            "Finder",
            [
                _el("AXMenuBarItem", "File"),
                _el("AXMenuBarItem", "Edit"),
                _el("AXMenuBarItem", "View"),
                _el("AXMenuBarItem", "Go"),
                _el("AXMenuBarItem", "Window"),
                _el("AXMenuBarItem", "Help"),
                _el("AXButton", "Back"),
                _el("AXButton", "Share"),
                _el("AXTextField", "Search"),
                _el("AXRow", "Documents"),
                _el("AXRow", "Downloads"),
                _el("AXRow", "Old receipts.zip"),
                _el("AXRow", "Budget.xlsx"),
            ],
            [
                ("move file trash", 0),
                ("move to trash", 0),
                ("trash file", 0),
                ("new folder", 0),
            ],
        ),
        (
            "Mail",
            [
                _el("AXRow", "Inbox"),
                _el("AXRow", "Archive"),
                _el("AXRow", "Trash"),
                _el("AXButton", "Reply"),
                _el("AXButton", "Forward"),
                _el("AXButton", "Archive"),
                _el("AXButton", "Delete"),
                _el("AXButton", "Compose"),
            ],
            [
                ("archive email", 5),
                ("reply email", 3),
                ("delete email", 6),
                ("forward email", 4),
            ],
        ),
        (
            "Safari",
            [
                _el("AXButton", "Go back"),
                _el("AXButton", "Reload this page"),
                _el("AXButton", "New Tab"),
                _el("AXButton", "Load more"),
                _el("AXButton", "Save"),
                _el("AXButton", "Continue"),
                _el("AXButton", "Add to Cart"),
            ],
            [
                ("load more", 3),
                ("save form", 4),
                ("click continue", 5),
                ("add to cart", 6),
            ],
        ),
    ]
    for i in range(n):
        app, els, pairs = groups[(i // 4) % len(groups)]
        query, tidx = pairs[i % len(pairs)]
        out.append(_make_sample(f"{prefix}_pos_{i}", "short_positive_decide", app, els, query, tidx, rng=None))
    return out


def gen_sequential_first_step(n: int, rng: random.Random, prefix: str) -> List[FusedSample]:
    """Two-part requests ('Turn off A and B', 'Select A and click B') -> always pick FIRST item A first!"""
    out: List[FusedSample] = []
    panes = ["Wi-Fi", "Bluetooth", "AirDrop", "Notifications", "Sound", "Focus", "Dark Mode", "Location Services"]
    els_settings = [_el("AXTextField", "Search")] + [_el("AXRow", p) for p in panes] + [_el("AXButton", "Done")]
    els_form = [
        _el("AXRadioButton", "Express shipping"),
        _el("AXRadioButton", "Standard shipping"),
        _el("AXCheckBox", "Gift wrap"),
        _el("AXCheckBox", "Email receipt"),
        _el("AXButton", "Continue"),
        _el("AXButton", "Save"),
    ]
    for i in range(n):
        if i % 2 == 0:
            a_idx = i % len(panes)
            b_idx = (a_idx + 1 + (i // len(panes)) % 3) % len(panes)
            act = rng.choice(["Turn off", "Turn on", "Disable", "Enable"])
            task = f"{act} {panes[a_idx]} and {panes[b_idx]}"
            out.append(_make_sample(f"{prefix}_seq_{i}", "sequential_first_step", "System Settings", els_settings, task, 1 + a_idx, rng=None))
        else:
            choices = [
                ("Select express shipping and then click Continue", 0),
                ("Choose standard shipping and click Save", 1),
                ("Check gift wrap and click Continue", 2),
                ("Enable email receipt and click Save", 3),
            ]
            task, tidx = choices[(i // 2) % len(choices)]
            out.append(_make_sample(f"{prefix}_seq_{i}", "sequential_first_step", "Safari", els_form, task, tidx, rng=None))
    return out


def gen_multistep_typing_first_click(n: int, rng: random.Random, prefix: str) -> List[FusedSample]:
    """Multi-step typing requests when a creation button or target field is on screen
    MUST click that button/field first (never premature `2=type` before opening/focusing!).
    """
    out: List[FusedSample] = []
    groups = [
        (
            "Notes",
            [
                _el("AXButton", "New Note"),
                _el("AXButton", "Delete"),
                _el("AXTextField", "Search"),
                _el("AXRow", "Shopping list"),
                _el("AXRow", "Ideas"),
            ],
            [
                ("Create a new note that says call the dentist", 0),
                ("Write a new note called Trip Plan", 0),
                ("Make a note saying pick up coffee", 0),
                ("Start a new note with packing checklist", 0),
            ],
        ),
        (
            "Reminders",
            [
                _el("AXButton", "Add Reminder"),
                _el("AXTextField", "Search"),
                _el("AXRow", "Today"),
                _el("AXRow", "Dentist"),
                _el("AXRow", "Buy milk"),
            ],
            [
                ("Add buy cat food to my reminders", 0),
                ("Add a reminder for renew passport", 0),
                ("Remind me to pay the water bill", 0),
                ("Put book train tickets on my list", 0),
            ],
        ),
        (
            "Calendar",
            [
                _el("AXButton", "New Event"),
                _el("AXButton", "Today"),
                _el("AXTextField", "Search"),
                _el("AXStaticText", "December"),
            ],
            [
                ("Add a new event called Design Sync", 0),
                ("Schedule a meeting called Sprint Demo", 0),
                ("Create an event for Team Lunch", 0),
                ("Add Dentist Appointment to my calendar", 0),
            ],
        ),
        (
            "Safari",
            [
                _el("AXButton", "Go back"),
                _el("AXButton", "Reload this page"),
                _el("AXTextField", "Street"),
                _el("AXTextField", "City"),
                _el("AXTextField", "Postal code"),
                _el("AXButton", "Save"),
                _el("AXButton", "Cancel"),
            ],
            [
                ("Enter Lisbon in the city field and click Save", 3),
                ("Type 42 Pine Street in the street field and Porto in the city field", 2),
                ("Fill in the postal code with 1000-001 and Save", 4),
                ("Put Berlin in the city box", 3),
            ],
        ),
    ]
    for i in range(n):
        app, els, pairs = groups[(i // 4) % len(groups)]
        task, tidx = pairs[i % len(pairs)]
        out.append(_make_sample(f"{prefix}_mt_{i}", "multistep_typing_first_click", app, els, task, tidx, rng=None))
    return out


def gen_menu_bar_workflow(n: int, rng: random.Random, prefix: str) -> List[FusedSample]:
    """File/Edit menu bar clicks when action is inside menu + open AXMenuItem + Shortcut role lists."""
    out: List[FusedSample] = []
    file_actions = [
        ("Move to Trash", [
            "Move the old receipts file to the trash",
            "Move the selected file to the trash",
            "Put this file in the trash",
            "Delete the selected file",
            "move file trash",
        ]),
        ("New Folder", [
            "Create a new folder",
            "Make a new folder called Invoices",
            "New folder",
        ]),
        ("Rename", [
            "Rename the selected file",
            "Rename this document to Summary",
        ]),
        ("Duplicate", [
            "Duplicate the selected file",
            "Make a copy of this file",
        ]),
        ("Print...", [
            "Print this document",
            "Print the current page",
        ]),
    ]
    shortcuts_list = [
        ("Move to Trash", ["Move the file to the trash", "Delete selected item"]),
        ("New Tab", ["Open a new tab", "Create another tab"]),
        ("Close Window", ["Close this window", "Dismiss window"]),
        ("Find", ["Find on this page", "Search inside document"]),
        ("Reload Page", ["Refresh the page", "Reload this website"]),
        ("New Folder", ["Create a new folder", "Make a folder"]),
        ("Print", ["Print this page", "Print document"]),
        ("Undo", ["Undo last change", "Revert that edit"]),
    ]

    for i in range(n):
        mode = i % 3
        if mode == 0:
            # Stage 1: Item selected in Finder/Preview/Notes, no top-level button -> click AXMenuBarItem "File"!
            _, prompts = rng.choice(file_actions)
            els = [
                _el("AXMenuBarItem", "File"),
                _el("AXMenuBarItem", "Edit"),
                _el("AXMenuBarItem", "View"),
                _el("AXMenuBarItem", "Go"),
                _el("AXMenuBarItem", "Window"),
                _el("AXMenuBarItem", "Help"),
                _el("AXButton", "Back"),
                _el("AXButton", "Forward"),
                _el("AXButton", "Share"),
                _el("AXTextField", "Search"),
                _el("AXRow", "Documents"),
                _el("AXRow", "Downloads"),
                _el("AXRow", "Budget.xlsx"),
                _el("AXRow", "Notes.txt"),
            ]
            target_idx = 0  # AXMenuBarItem "File"
            out.append(_make_sample(f"{prefix}_menu_{i}", "menu_bar_workflow", "Finder", els, rng.choice(prompts), target_idx, rng=rng))
        elif mode == 1:
            # Stage 2: File menu is OPEN -> pick exact AXMenuItem!
            item_lbl, prompts = rng.choice(file_actions)
            els = [
                _el("AXMenuBarItem", "File"),
                _el("AXMenuBarItem", "Edit"),
                _el("AXMenuItem", "New Finder Window"),
                _el("AXMenuItem", "New Folder"),
                _el("AXMenuItem", "Open"),
                _el("AXMenuItem", "Close Window"),
                _el("AXMenuItem", "Get Info"),
                _el("AXMenuItem", "Rename"),
                _el("AXMenuItem", "Duplicate"),
                _el("AXMenuItem", "Move to Trash"),
                _el("AXMenuItem", "Export as PDF..."),
                _el("AXMenuItem", "Print..."),
            ]
            target_idx = next(idx for idx, e in enumerate(els) if e["label"] == item_lbl)
            out.append(_make_sample(f"{prefix}_menu_{i}", "menu_bar_workflow", "Finder", els, rng.choice(prompts), target_idx, rng=rng))
        else:
            # Stage 3: decideShortcuts format (role == "Shortcut")
            els = [_el("Shortcut", lbl) for lbl, _ in shortcuts_list]
            if i % 6 == 2:
                # Negative shortcut: request has no matching shortcut -> 0 (none)
                task = rng.choice(["Turn on dark mode", "Reply to the email", "Add to cart", "Scroll down"])
                out.append(_make_sample(f"{prefix}_menu_{i}", "menu_bar_workflow", "macOS", els, task, None, route_digit="0", rng=rng))
            else:
                pick = rng.randrange(len(shortcuts_list))
                task = rng.choice(shortcuts_list[pick][1])
                out.append(_make_sample(f"{prefix}_menu_{i}", "menu_bar_workflow", "macOS", els, task, pick, rng=rng))
    return out


def gen_indirect_app_open(n: int, rng: random.Random, prefix: str, dev_manifest_path: Path | None) -> List[FusedSample]:
    """Indirect app implication (e.g. 'Show me a map' -> open Maps) when currently in a DIFFERENT app."""
    out: List[FusedSample] = []
    screens = {
        "Safari": [
            _el("AXButton", "Back"),
            _el("AXButton", "Forward"),
            _el("AXButton", "Reload"),
            _el("AXTextField", "Search Google or enter address"),
            _el("AXButton", "Downloads"),
            _el("AXButton", "New Tab"),
            _el("AXLink", "News"),
            _el("AXLink", "Documentation"),
        ],
        "Finder": [
            _el("AXMenuBarItem", "File"),
            _el("AXMenuBarItem", "Edit"),
            _el("AXButton", "Back"),
            _el("AXTextField", "Search"),
            _el("AXRow", "Desktop"),
            _el("AXRow", "Documents"),
            _el("AXRow", "Downloads"),
            _el("AXRow", "Report.pdf"),
        ],
        "Notes": [
            _el("AXButton", "New Note"),
            _el("AXTextField", "Search"),
            _el("AXRow", "Ideas"),
            _el("AXRow", "Grocery list"),
            _el("AXTextArea", "Note body"),
        ],
    }
    indirect_requests: List[Tuple[str, str]] = [
        ("Maps", "Show me a map"),
        ("Maps", "Show me a map of Lisbon"),
        ("Maps", "Get directions to the airport"),
        ("Maps", "Pull up a map"),
        ("Mail", "Check my email"),
        ("Mail", "Read my latest emails"),
        ("Mail", "Open the email about the invoice"),
        ("Mail", "Reply to the shipping confirmation email"),
        ("Reminders", "Add buy milk to my reminders"),
        ("Reminders", "Check my to-do list"),
        ("Reminders", "Show my reminders"),
        ("Calendar", "Check my schedule for tomorrow"),
        ("Calendar", "Add a dentist appointment to my calendar"),
        ("Calendar", "What meetings do I have today?"),
        ("Messages", "Text Mom that I am on my way"),
        ("Messages", "Send a message to Alex"),
        ("Music", "Play some jazz music"),
        ("Music", "Put on my workout playlist"),
        ("Weather", "Check the weather forecast"),
        ("Weather", "Is it going to rain today?"),
        ("Notes", "Write a quick note about the meeting"),
        ("Calculator", "Open a calculator"),
        ("Safari", "Open the GitHub issues page"),
        ("Safari", "Search the web for sourdough recipes"),
    ]

    # Also load strictly split == "dev" open-app commands from bench/natural/manifest.json
    dev_open_cmds: List[Tuple[str, str]] = []
    if dev_manifest_path and dev_manifest_path.exists():
        manifest = json.loads(dev_manifest_path.read_text(encoding="utf-8"))
        for item in manifest.get("items", []):
            if item.get("split") != "dev":
                continue
            acts = item.get("acceptable_first_actions", [])
            if any(a.get("type") == "open" for a in acts):
                front = item.get("front", "Finder")
                dev_open_cmds.append((front, item["command"]))

    for i in range(n):
        if dev_open_cmds and i % 3 == 0:
            front, cmd = dev_open_cmds[(i // 3) % len(dev_open_cmds)]
            app_screen = screens.get(front, screens["Finder"])
            out.append(_make_sample(f"{prefix}_open_{i}", "indirect_app_open", front, app_screen, cmd, None, route_digit="4", rng=rng))
        else:
            target_app, cmd = indirect_requests[i % len(indirect_requests)]
            # Always pick a DIFFERENT frontmost app so `open` (4) is unambiguously required
            other_apps = [a for a in screens.keys() if a != target_app]
            front = rng.choice(other_apps)
            out.append(_make_sample(f"{prefix}_open_{i}", "indirect_app_open", front, screens[front], cmd, None, route_digit="4", rng=rng))
    return out


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    base_teacher_path = root / "rsi-runs" / "teacher_screen2ax.jsonl"
    out_train_path = root / "rsi-runs" / "teacher_v7_multistep.jsonl"
    out_eval_path = root / "rsi-runs" / "eval_multistep_dev.jsonl"
    manifest_path = root / "bench" / "natural" / "manifest.json"

    base_samples = load_samples(base_teacher_path) if base_teacher_path.exists() else []
    print(f"Loaded {len(base_samples)} existing Screen2AX + author-distilled samples.")

    rng_train = random.Random(20260707)
    new_train: List[FusedSample] = []
    new_train.extend(gen_same_name_disambig(84, rng_train, "v7tr"))
    new_train.extend(gen_explore_pagination(72, rng_train, "v7tr"))
    new_train.extend(gen_absent_short_query(64, rng_train, "v7tr"))
    new_train.extend(gen_menu_bar_workflow(96, rng_train, "v7tr"))
    new_train.extend(gen_indirect_app_open(80, rng_train, "v7tr", manifest_path))
    new_train.extend(gen_answer_from_image(48, rng_train, "v7tr"))
    new_train.extend(gen_settings_sidebar_nav(64, rng_train, "v7tr"))
    new_train.extend(gen_short_positive_decide(80, rng_train, "v7tr"))
    new_train.extend(gen_sequential_first_step(48, rng_train, "v7tr"))
    new_train.extend(gen_multistep_typing_first_click(64, rng_train, "v7tr"))
    # Add shuffled-order twins for 25% of click-target samples to lock in order invariance
    twins = [
        shuffle_sample(s, seed=77000 + idx)
        for idx, s in enumerate(new_train)
        if s.target in ELEMENT_IDS and idx % 4 == 0
    ]
    combined = base_samples + new_train + twins
    save_samples(combined, out_train_path)
    print(f"Saved {len(combined)} combined v7 teacher samples -> {out_train_path}")

    # Disjoint synthetic multi-step dev evaluation set (completely separate seed, no manifest reuse)
    rng_eval = random.Random(998877)
    eval_samples: List[FusedSample] = []
    eval_samples.extend(gen_same_name_disambig(20, rng_eval, "v7ev"))
    eval_samples.extend(gen_explore_pagination(16, rng_eval, "v7ev"))
    eval_samples.extend(gen_absent_short_query(12, rng_eval, "v7ev"))
    eval_samples.extend(gen_menu_bar_workflow(20, rng_eval, "v7ev"))
    eval_samples.extend(gen_indirect_app_open(16, rng_eval, "v7ev", None))
    eval_samples.extend(gen_answer_from_image(12, rng_eval, "v7ev"))
    eval_samples.extend(gen_settings_sidebar_nav(16, rng_eval, "v7ev"))
    eval_samples.extend(gen_short_positive_decide(16, rng_eval, "v7ev"))
    eval_samples.extend(gen_sequential_first_step(12, rng_eval, "v7ev"))
    eval_samples.extend(gen_multistep_typing_first_click(16, rng_eval, "v7ev"))
    save_samples(eval_samples, out_eval_path)
    print(f"Saved {len(eval_samples)} disjoint multi-step eval samples -> {out_eval_path}")


if __name__ == "__main__":
    main()
