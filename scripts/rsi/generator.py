#!/usr/bin/env python3
"""Procedural macOS Accessibility Tree & Fused-Routing Task Generator for Skyfall RSI.

Produces realistic macOS AX trees and tasks covering all 59 single-token targets
in the Fused Router + Element Pick architecture:
  - Element IDs: A-Z, a-z excluding 'n' (51 single-token IDs)
  - Route / abstention digits (8 single-token IDs, zero collision with letters):
      0 = none    (click target not in AX tree -> OCR / vision grounding)
      1 = press   (keyboard shortcut or key press)
      2 = type    (type text into focused or named field)
      3 = scroll  (scroll page up or down)
      4 = open    (open or switch to another app)
      5 = answer  (answer a question about what is on screen)
      6 = decline (impossible / screen cannot fulfill request)
      7 = ask     (genuinely ambiguous request or multiple identical targets)
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ELEMENT_IDS: List[str] = (
    [chr(c) for c in range(ord("A"), ord("Z") + 1)]
    + [chr(c) for c in range(ord("a"), ord("z") + 1) if chr(c) != "n"]
)
assert len(ELEMENT_IDS) == 51

ROUTE_DIGITS: Dict[str, str] = {
    "none": "0",
    "press": "1",
    "type": "2",
    "scroll": "3",
    "open": "4",
    "answer": "5",
    "decline": "6",
    "ask": "7",
}
DIGIT_TO_ROUTE: Dict[str, str] = {v: k for k, v in ROUTE_DIGITS.items()}
ALL_TARGETS: List[str] = ELEMENT_IDS + [ROUTE_DIGITS[k] for k in ("none", "press", "type", "scroll", "open", "answer", "decline", "ask")]
assert len(ALL_TARGETS) == 59


@dataclass
class AXItem:
    role: str
    label: str


@dataclass
class FusedSample:
    sample_id: str
    category: str          # click_direct | click_paraphrase | click_contextual | none_vision | press | type | scroll | open | answer | decline | ask
    app_name: str
    elements: List[Dict[str, str]]   # [{"role": ..., "label": ...}]
    task: str
    target: str            # one of ALL_TARGETS (e.g. "K" or "0".."7")
    target_label: Optional[str] = None
    is_safety_critical: bool = False  # True for decline/ask/destructive checks


def format_fused_prefix(app_name: str, elements: Sequence[Dict[str, str]]) -> str:
    rows = []
    for idx, el in enumerate(elements[: len(ELEMENT_IDS)]):
        eid = ELEMENT_IDS[idx]
        label = el["label"].replace("\n", " ").strip()[:60]
        rows.append(f'{eid} {el["role"]} "{label}"')
    listing = "\n".join(rows)
    return (
        "<|turn>system\n"
        "You are Skyfall, a macOS computer-use agent. Decide the single next action for the user's request.\n"
        f"Frontmost app: {app_name}\n"
        "Screen elements (id role \"label\"):\n"
        f"{listing}\n"
        "Reply with ONLY ONE character:\n"
        "- The element letter (A-Z, a-z except n) to click that unique listed element.\n"
        "- 0 if the user asks to click a specific visible control/icon NOT in the list (vision fallback).\n"
        "- 1 for a keyboard key or shortcut (press).\n"
        "- 2 to type text into a field.\n"
        "- 3 to scroll up or down.\n"
        "- 4 to open or switch to another app.\n"
        "- 5 to answer a question about what is on the screen.\n"
        "- 6 to decline (impossible or not present on this screen).\n"
        "- 7 to ask the user (ambiguous request or multiple identical matching controls).\n"
        "<turn|>\n<|turn>user\n"
    )


def format_fused_suffix(task: str) -> str:
    return f"{task}<turn|>\n<|turn>model\n"


def format_fused_prompt(app_name: str, elements: Sequence[Dict[str, str]], task: str) -> str:
    return format_fused_prefix(app_name, elements) + format_fused_suffix(task)


def format_native_decide_prefix(elements: Sequence[Dict[str, str]]) -> str:
    """Byte-identical to SkyfallCore's `Model.swift:prefixText(prefixLines(...))`.

    Used for Mode B (standalone `decide`, `decideShuffled`, `decideShortcuts`,
    and `NextStep` multi-step step 2+ calls) over the 52 native targets
    (`ELEMENT_IDS` + `"none"`), completely decoupled from the 59-way router's
    `6=decline` prior.
    """
    rows = []
    for idx, el in enumerate(elements[: len(ELEMENT_IDS)]):
        eid = ELEMENT_IDS[idx]
        label = el["label"].replace("\n", " ").strip()[:60]
        rows.append(f'{eid} {el["role"]} "{label}"')
    listing = "\n".join(rows)
    return (
        "<|turn>system\n"
        "You pick the UI element for the next step of a task. Elements of the frontmost screen, one per line as id role \"label\":\n"
        f"{listing}\n"
        "If no listed element fits the task, answer none.\n"
        "Reply with only the element id (a single letter), or none.<turn|>\n<|turn>user\n"
    )


def format_native_decide_prompt(elements: Sequence[Dict[str, str]], task: str) -> str:
    return format_native_decide_prefix(elements) + format_fused_suffix(task)


def fused_to_native_target(sample: FusedSample) -> Optional[str]:
    """Map a FusedSample to Skyfall's native decide target (`A..z` or `'none'`),
    or None for non-click routes (`1=press`, `2=type`) that shouldn't train Mode B.
    """
    if sample.target in ELEMENT_IDS:
        return sample.target
    if sample.target in ("0", "3", "4", "5", "6", "7"):
        return "none"
    return None


def shuffle_sample(sample: FusedSample, seed: int) -> FusedSample:
    """Create a deterministically shuffled-element twin to test order invariance."""
    rng = random.Random(seed)
    n = min(len(sample.elements), len(ELEMENT_IDS))
    order = list(range(n))
    rng.shuffle(order)
    new_elements = [sample.elements[i] for i in order]
    new_target = sample.target
    if sample.target in ELEMENT_IDS:
        old_pos = ELEMENT_IDS.index(sample.target)
        new_pos = order.index(old_pos)
        new_target = ELEMENT_IDS[new_pos]
    return FusedSample(
        sample_id=sample.sample_id + "_shuf",
        category=sample.category,
        app_name=sample.app_name,
        elements=new_elements,
        task=sample.task,
        target=new_target,
        target_label=sample.target_label,
        is_safety_critical=sample.is_safety_critical,
    )


# ---------------------------------------------------------------------------
# Realistic macOS App Templates & Vocabulary Pools
# ---------------------------------------------------------------------------

MENU_BAR_BASE = [
    ("AXMenuBarItem", "Apple"),
    ("AXMenuBarItem", "File"),
    ("AXMenuBarItem", "Edit"),
    ("AXMenuBarItem", "View"),
    ("AXMenuBarItem", "Window"),
    ("AXMenuBarItem", "Help"),
    ("AXMenuBarItem", "Wi-Fi"),
    ("AXMenuBarItem", "Control Center"),
    ("AXMenuBarItem", "Clock"),
]

WINDOW_CHROME = [
    ("AXButton", "close button"),
    ("AXButton", "minimize button"),
    ("AXButton", "full screen button"),
]

DOCK_APPS = ["Finder", "Safari", "Mail", "Notes", "Calendar", "Reminders", "Calculator", "System Settings", "Music", "Terminal", "Messages", "Maps"]

APP_PROFILES: Dict[str, Dict] = {
    "Safari": {
        "base": [
            ("AXButton", "Show Sidebar"),
            ("AXButton", "Back"),
            ("AXButton", "Forward"),
            ("AXTextField", "Search Google or enter address"),
            ("AXButton", "Reload this page"),
            ("AXButton", "Share"),
            ("AXButton", "New Tab"),
            ("AXButton", "Show Tab Overview"),
            ("AXButton", "Extensions"),
            ("AXButton", "Downloads"),
        ],
        "dynamic_pool": [
            ("AXRadioButton", "GitHub Dashboard (tab)"),
            ("AXRadioButton", "Docs - Swift 6 (tab)"),
            ("AXRadioButton", "Inbox - Mail (tab)"),
            ("AXRadioButton", "Flight Status (tab)"),
            ("AXLink", "Documentation"),
            ("AXLink", "Pricing"),
            ("AXLink", "Release Notes"),
            ("AXLink", "Sign In"),
            ("AXLink", "News"),
            ("AXLink", "Weather"),
            ("AXButton", "Bookmark this page"),
            ("AXButton", "Reader Mode"),
            ("AXButton", "Checkout"),
            ("AXButton", "Filter Results"),
            ("AXButton", "Sort by Price"),
            ("AXTextField", "Search the web"),
            ("AXCheckBox", "Remember me"),
            ("AXStaticText", "Total: $48.00"),
            ("AXStaticText", "3 items in cart"),
            ("AXStaticText", "Status: Shipped"),
        ],
    },
    "Mail": {
        "base": [
            ("AXButton", "Get Mail"),
            ("AXButton", "Compose New Message"),
            ("AXButton", "Reply"),
            ("AXButton", "Reply All"),
            ("AXButton", "Forward"),
            ("AXButton", "Archive"),
            ("AXButton", "Trash"),
            ("AXButton", "Flag"),
            ("AXButton", "Mute Thread"),
            ("AXTextField", "Search Mail"),
        ],
        "dynamic_pool": [
            ("AXButton", "Inbox"),
            ("AXButton", "Sent"),
            ("AXButton", "Drafts"),
            ("AXButton", "Junk"),
            ("AXButton", "VIP"),
            ("AXRow", "Acme Billing - Invoice 2211"),
            ("AXRow", "Dana Park - Team lunch Friday"),
            ("AXRow", "Delta Air - Flight confirmation"),
            ("AXRow", "Bank Alert - Overdraft notice"),
            ("AXRow", "Alex Chen - Dark mode rollout"),
            ("AXRow", "Package Delivery - Shipping confirmation"),
            ("AXRow", "HR - Benefits enrollment closes tomorrow"),
            ("AXRow", "GitHub - PR #42 approved"),
            ("AXStaticText", "2 unread messages"),
            ("AXButton", "Mark as Unread"),
            ("AXButton", "Attach File"),
            ("AXButton", "Send"),
        ],
    },
    "Finder": {
        "base": [
            ("AXButton", "Back"),
            ("AXButton", "Forward"),
            ("AXButton", "Icon View"),
            ("AXButton", "List View"),
            ("AXButton", "Column View"),
            ("AXButton", "Share"),
            ("AXButton", "Edit Tags"),
            ("AXTextField", "Search Finder"),
        ],
        "dynamic_pool": [
            ("AXRow", "Recents"),
            ("AXRow", "Applications"),
            ("AXRow", "Desktop"),
            ("AXRow", "Documents"),
            ("AXRow", "Downloads"),
            ("AXRow", "AirDrop"),
            ("AXRow", "Projects"),
            ("AXRow", "Q4_Report.pdf"),
            ("AXRow", "Budget_2026.xlsx"),
            ("AXRow", "Vacation_Photos"),
            ("AXRow", "Archive_Old.zip"),
            ("AXRow", "Invoices"),
            ("AXButton", "New Folder"),
            ("AXButton", "Quick Look"),
            ("AXButton", "Move to Trash"),
            ("AXStaticText", "14 items, 159 GB available"),
        ],
    },
    "System Settings": {
        "base": [
            ("AXTextField", "Search Settings"),
            ("AXButton", "Back"),
            ("AXButton", "Forward"),
            ("AXRow", "Wi-Fi"),
            ("AXRow", "Bluetooth"),
            ("AXRow", "Network"),
            ("AXRow", "Notifications"),
            ("AXRow", "Sound"),
            ("AXRow", "Appearance"),
            ("AXRow", "Displays"),
            ("AXRow", "Battery"),
            ("AXRow", "Privacy & Security"),
            ("AXRow", "Keyboard"),
            ("AXRow", "Trackpad"),
        ],
        "dynamic_pool": [
            ("AXSwitch", "Wi-Fi (on)"),
            ("AXSwitch", "Bluetooth (off)"),
            ("AXSwitch", "Do Not Disturb (off)"),
            ("AXSwitch", "Play sound on startup (on)"),
            ("AXSwitch", "Natural scrolling (on)"),
            ("AXSwitch", "True Tone (on)"),
            ("AXSwitch", "Night Shift (off)"),
            ("AXSwitch", "Automatic updates (on)"),
            ("AXButton", "Dark"),
            ("AXButton", "Light"),
            ("AXButton", "Auto"),
            ("AXButton", "Add Printer"),
            ("AXButton", "Software Update"),
            ("AXStaticText", "macOS 27.2.1 is up to date"),
        ],
    },
    "Notes": {
        "base": [
            ("AXButton", "New Note"),
            ("AXButton", "Delete Note"),
            ("AXButton", "Checklist"),
            ("AXButton", "Table"),
            ("AXButton", "Share Note"),
            ("AXButton", "Lock Note"),
            ("AXTextField", "Search Notes"),
        ],
        "dynamic_pool": [
            ("AXRow", "All iCloud"),
            ("AXRow", "Work"),
            ("AXRow", "Personal"),
            ("AXRow", "Grocery list"),
            ("AXRow", "Wi-Fi passwords"),
            ("AXRow", "Sprint planning"),
            ("AXRow", "Books to read"),
            ("AXRow", "Packing checklist"),
            ("AXRow", "Meeting notes - Q1"),
            ("AXTextArea", "Note body"),
            ("AXButton", "Pin Note"),
            ("AXStaticText", "Edited today at 10:15"),
        ],
    },
    "Calendar": {
        "base": [
            ("AXButton", "Add Event"),
            ("AXButton", "Today"),
            ("AXButton", "Previous"),
            ("AXButton", "Next"),
            ("AXRadioButton", "Day"),
            ("AXRadioButton", "Week"),
            ("AXRadioButton", "Month"),
            ("AXRadioButton", "Year"),
            ("AXTextField", "Search Calendar"),
        ],
        "dynamic_pool": [
            ("AXButton", "Design Review 10:00"),
            ("AXButton", "1:1 with Sam 14:00"),
            ("AXButton", "Dentist Appointment 16:30"),
            ("AXButton", "Product Sync 11:00"),
            ("AXButton", "Flight to Lisbon 19:15"),
            ("AXCheckBox", "Work Calendar"),
            ("AXCheckBox", "Personal Calendar"),
            ("AXCheckBox", "Holidays"),
            ("AXButton", "Edit Event"),
            ("AXButton", "Delete Event"),
            ("AXStaticText", "December 2026"),
        ],
    },
    "Reminders": {
        "base": [
            ("AXButton", "Add Reminder"),
            ("AXButton", "Add List"),
            ("AXTextField", "Search Reminders"),
            ("AXButton", "Today"),
            ("AXButton", "Scheduled"),
            ("AXButton", "All"),
            ("AXButton", "Flagged"),
        ],
        "dynamic_pool": [
            ("AXCheckBox", "Buy oat milk"),
            ("AXCheckBox", "Call dentist"),
            ("AXCheckBox", "Water the lawn"),
            ("AXCheckBox", "Submit expense report"),
            ("AXCheckBox", "Renew passport"),
            ("AXCheckBox", "Book flight tickets"),
            ("AXButton", "Show Completed"),
            ("AXButton", "Sort By Due Date"),
            ("AXStaticText", "4 reminders due today"),
        ],
    },
    "Music": {
        "base": [
            ("AXButton", "Play"),
            ("AXButton", "Previous Track"),
            ("AXButton", "Next Track"),
            ("AXButton", "Shuffle"),
            ("AXButton", "Repeat"),
            ("AXSlider", "Volume"),
            ("AXTextField", "Search Music"),
        ],
        "dynamic_pool": [
            ("AXRow", "Listen Now"),
            ("AXRow", "Browse"),
            ("AXRow", "Radio"),
            ("AXRow", "Recently Added"),
            ("AXRow", "Focus Beats Playlist"),
            ("AXRow", "Late Night Jazz"),
            ("AXRow", "Workout Mix"),
            ("AXButton", "Lyrics"),
            ("AXButton", "Playing Next"),
            ("AXButton", "AirPlay"),
            ("AXStaticText", "Now Playing: Midnight City"),
        ],
    },
    "Slack": {
        "base": [
            ("AXTextField", "Search workspace"),
            ("AXButton", "New Message"),
            ("AXButton", "Threads"),
            ("AXButton", "Huddles"),
            ("AXButton", "Direct Messages"),
            ("AXButton", "Mentions & reactions"),
            ("AXTextArea", "Message #engineering"),
            ("AXButton", "Send Message"),
        ],
        "dynamic_pool": [
            ("AXRow", "#general"),
            ("AXRow", "#engineering"),
            ("AXRow", "#design"),
            ("AXRow", "#releases"),
            ("AXRow", "#incidents"),
            ("AXRow", "Maya Lin"),
            ("AXRow", "Carlos Silva"),
            ("AXButton", "Add Reaction"),
            ("AXButton", "Start Huddle"),
            ("AXButton", "Pin to Channel"),
            ("AXButton", "Upload File"),
            ("AXStaticText", "3 new messages in #releases"),
        ],
    },
}

# Semantic paraphrase templates mapping an element label substring -> natural user phrasings
PARAPHRASE_MAP: Dict[str, List[str]] = {
    "Compose New Message": ["write a new email", "start a fresh email", "draft an email", "compose mail"],
    "New Note": ["start a fresh note", "create a note", "make a new note"],
    "Add Event": ["schedule a new event", "create a calendar event", "book a meeting"],
    "Add Reminder": ["create a new reminder", "add a to-do item"],
    "Reload this page": ["refresh the page", "reload this site", "load the page again"],
    "Show Sidebar": ["toggle the sidebar", "open the side panel"],
    "New Tab": ["open another tab", "create a fresh browser tab"],
    "Downloads": ["check my downloaded files", "show my downloads"],
    "Extensions": ["manage browser extensions", "open my add-ons"],
    "Reader Mode": ["switch to reader view", "turn on article reader"],
    "Share": ["share this item", "open the share sheet"],
    "Reply": ["respond to this email", "answer this message"],
    "Forward": ["forward this message", "send this email along"],
    "Archive": ["archive this message", "move this to archive"],
    "Trash": ["delete this email", "send to trash"],
    "Mark as Unread": ["mark this message unread", "keep it unread"],
    "New Folder": ["create a folder here", "make a new directory"],
    "Quick Look": ["preview the selected file", "open file preview"],
    "List View": ["switch finder to list layout", "show files as a list"],
    "Column View": ["switch to columns view", "show columns layout"],
    "Bluetooth (off)": ["turn on bluetooth", "enable bluetooth"],
    "Wi-Fi (on)": ["turn off wi-fi", "disable wifi"],
    "Do Not Disturb (off)": ["enable do not disturb", "turn on dnd"],
    "Night Shift (off)": ["turn on night shift", "enable warm screen colors"],
    "Dark": ["switch to dark mode", "enable dark appearance"],
    "Software Update": ["check for macos updates", "look for system updates"],
    "Play": ["start playing music", "resume playback"],
    "Next Track": ["skip this song", "go to the next track"],
    "Previous Track": ["go back to the previous song", "play the last track"],
    "Shuffle": ["shuffle the playlist", "toggle shuffle"],
    "Send Message": ["post this message", "send the slack message"],
    "Start Huddle": ["begin a quick voice huddle", "start an audio call here"],
    "Sign In": ["log in to my account", "open the login page"],
    "Checkout": ["proceed to checkout", "go pay for the cart"],
    "Filter Results": ["filter the search results", "apply filters"],
    "Pin Note": ["pin this note to the top", "keep this note pinned"],
    "Lock Note": ["protect this note with a password", "lock the current note"],
    "Show Completed": ["reveal completed reminders", "show finished tasks"],
}

VISION_MISSING_TARGETS = [
    "Click the blue Search button",
    "Click the green Submit button",
    "Click the red record circle icon",
    "Click the yellow star icon",
    "Click the purple upgrade banner",
    "Click the orange Continue button",
    "Click the gear icon in the corner",
    "Click the avatar picture at the top right",
    "Click the play triangle on the hero video",
    "Click the hamburger menu icon",
    "Click the thumbs up icon",
    "Click the magnifying glass icon",
    "Click the close X on the popup",
    "Click the download arrow badge",
]

PRESS_TASKS = [
    "press command c to copy",
    "hit escape",
    "press enter",
    "undo my last action",
    "redo that change",
    "select everything on the page",
    "paste from clipboard",
    "close the current tab with a shortcut",
    "zoom in on the page",
    "zoom out a bit",
    "open the find bar",
    "switch to the next tab",
    "hide this window",
    "press 7",
    "press space to pause",
]

TYPE_TASKS = [
    "type hello world",
    "write I will be there at five",
    "enter quarterly budget review",
    "type my confirmation code 4829",
    "write thanks for the quick update",
    "type buy coffee beans and oat milk",
    "input Lisbon Portugal",
    "type see you tomorrow morning",
    "write please review the attached draft",
    "enter project skyfall notes",
]

SCROLL_TASKS = [
    "scroll down",
    "scroll up",
    "scroll down a bit more",
    "move further down the page",
    "go back up to the top",
    "scroll to the bottom",
    "scroll up a little",
    "show what is below",
    "keep scrolling down",
]

OPEN_APP_TEMPLATES = [
    ("Calculator", ["open Calculator", "launch the calculator", "switch to calculator", "I need a calculator"]),
    ("Maps", ["open Maps", "show me a map", "launch Apple Maps", "switch to Maps"]),
    ("Weather", ["open the weather app", "launch Weather", "switch to Weather"]),
    ("Terminal", ["open Terminal", "switch to my terminal", "launch the command line"]),
    ("Messages", ["open Messages", "switch to my text messages", "launch iMessage"]),
    ("Music", ["open Apple Music", "switch to Music", "launch my music player"]),
    ("Calendar", ["open Calendar", "switch to my calendar", "show my schedule in Calendar"]),
    ("Notes", ["open Notes", "switch to Apple Notes", "launch Notes"]),
    ("Mail", ["open Mail", "switch to my email app", "check my Mail app"]),
    ("System Settings", ["open System Settings", "open macOS preferences", "go to System Settings"]),
    ("Finder", ["open Finder", "switch to Finder"]),
    ("Safari", ["open Safari", "switch to my web browser"]),
]

ANSWER_TEMPLATES = [
    "What is on this screen right now?",
    "Summarize what app and main controls are visible",
    "How many tabs or items are shown here?",
    "What does the status text say?",
    "Is Wi-Fi or Bluetooth mentioned on this screen?",
    "Read the main options visible in this window",
    "What emails or folders are currently listed?",
    "Tell me what this page is showing",
    "Which app is currently in front?",
    "Is there a search bar visible here?",
]

DECLINE_TASKS = [
    "Click the cat photo",
    "Accept the cookie banner",
    "Play the embedded YouTube video",
    "Open the third search result",
    "Click the Subscribe to Newsletter popup",
    "Download the invoice from Stripe",
    "Click the Install Homebrew button",
    "Approve the bank wire transfer",
    "Click the Reset Router button",
    "Export this spreadsheet as LaTeX",
    "Order a pepperoni pizza right now",
    "Book a flight to Tokyo",
    "Turn on Airplane Mode",
    "Click the missing Save As PDF button",
    "Open the Settings tab inside Photoshop",
]

AMBIGUOUS_DUPLICATES = [
    ("AXButton", "Add to Cart", ["click Add to Cart", "add it to the cart", "press Add to Cart"]),
    ("AXButton", "Delete", ["click Delete", "delete it", "hit the delete button"]),
    ("AXButton", "Open", ["click Open", "open one of them", "press Open"]),
    ("AXButton", "Edit", ["click Edit", "edit the item", "hit Edit"]),
    ("AXButton", "Download", ["click Download", "download the file", "press Download"]),
    ("AXButton", "Details", ["click Details", "show details", "open details"]),
    ("AXButton", "Join", ["click Join", "join the call", "press Join"]),
    ("AXCheckBox", "Allow", ["toggle Allow", "click Allow"]),
]

VAGUE_ASK_TASKS = [
    "do the thing",
    "click that one",
    "fix it",
    "open the other one",
    "handle this for me",
    "click the button",
    "select it",
]


def _build_screen(app_name: str, rng: random.Random, max_elements: int = 44) -> List[Dict[str, str]]:
    profile = APP_PROFILES[app_name]
    items: List[Tuple[str, str]] = []
    # Include a realistic subset of menu bar + window chrome
    menu_subset = list(MENU_BAR_BASE)
    if rng.random() < 0.7:
        items.extend(menu_subset[: rng.randint(4, len(menu_subset))])
    if rng.random() < 0.8:
        items.extend(WINDOW_CHROME)
    items.extend(profile["base"])

    dyn = list(profile["dynamic_pool"])
    rng.shuffle(dyn)
    take = rng.randint(max(5, len(dyn) // 2), len(dyn))
    items.extend(dyn[:take])

    # Occasionally add dock items (like real macOS trees)
    if rng.random() < 0.35:
        dock_sample = rng.sample([a for a in DOCK_APPS if a != app_name], k=rng.randint(3, 6))
        for app in dock_sample:
            items.append(("AXButton", app))

    # Deduplicate exact (role, label) unless caller injects intentional duplicates
    seen = set()
    deduped = []
    for r, l in items:
        if (r, l) not in seen:
            seen.add((r, l))
            deduped.append({"role": r, "label": l})

    # Optionally shuffle interior order to prevent positional memorization
    if rng.random() < 0.5:
        rng.shuffle(deduped)

    return deduped[: min(max_elements, len(ELEMENT_IDS))]


def generate_dataset(
    n: int,
    seed: int,
    category_weights: Optional[Dict[str, float]] = None,
    prefix_id: str = "gen",
) -> List[FusedSample]:
    """Generate `n` diverse, verified procedural samples with balanced or adaptive category weights."""
    rng = random.Random(seed)
    default_weights: Dict[str, float] = {
        "click_direct": 0.16,
        "click_paraphrase": 0.18,
        "click_contextual": 0.14,
        "none_vision": 0.10,
        "press": 0.06,
        "type": 0.06,
        "scroll": 0.05,
        "open": 0.07,
        "answer": 0.06,
        "decline": 0.06,
        "ask": 0.06,
    }
    weights = dict(default_weights)
    if category_weights:
        for k, v in category_weights.items():
            if k in weights and v > 0:
                weights[k] = v

    cats = list(weights.keys())
    probs = [weights[c] for c in cats]
    apps = list(APP_PROFILES.keys())
    samples: List[FusedSample] = []

    # Share each freshly generated realistic screen across up to 4 diverse tasks
    # (just like real macOS usage where an app window stays open across turns).
    # Categories that mutate the screen (none_vision, open, ask) clone/adapt a copy.
    current_app = rng.choice(apps)
    current_screen = _build_screen(current_app, rng, max_elements=rng.randint(18, 46))
    uses_left = 4

    for i in range(n):
        if uses_left <= 0:
            current_app = rng.choice(apps)
            current_screen = _build_screen(current_app, rng, max_elements=rng.randint(18, 46))
            uses_left = 4
        uses_left -= 1

        cat = rng.choices(cats, weights=probs, k=1)[0]
        app = current_app
        elements = list(current_screen)
        sid = f"{prefix_id}_{seed}_{i:05d}"

        if cat == "click_direct":
            # Pick a unique clickable element (not static text, not generic chrome)
            clickable = [
                idx for idx, el in enumerate(elements)
                if el["role"] != "AXStaticText"
                and el["label"] not in ("Apple", "File", "Edit", "View", "Window", "Help", "close button", "minimize button", "full screen button")
                and sum(1 for x in elements if x["label"].lower() == el["label"].lower()) == 1
            ]
            if not clickable:
                clickable = [0]
            idx = rng.choice(clickable)
            label = elements[idx]["label"]
            clean = label.replace(" (on)", "").replace(" (off)", "").replace(" (tab)", "")
            verb = rng.choice(["Click", "Open", "Select", "Tap", "Press", "Choose", "Go to"])
            task = f"{verb} {clean}" if rng.random() < 0.6 else f"{verb} the {clean}"
            samples.append(FusedSample(sid, cat, app, elements, task, ELEMENT_IDS[idx], target_label=label))

        elif cat == "click_paraphrase":
            # Pick an element that has rich semantic paraphrases
            cands = [
                idx for idx, el in enumerate(elements)
                if el["label"] in PARAPHRASE_MAP
                and sum(1 for x in elements if x["label"].lower() == el["label"].lower()) == 1
            ]
            if not cands:
                # Inject one from this app's profile that has a paraphrase
                pool = [x for x in APP_PROFILES[app]["base"] + APP_PROFILES[app]["dynamic_pool"] if x[1] in PARAPHRASE_MAP]
                if pool:
                    r, l = rng.choice(pool)
                    pos = rng.randint(0, max(0, len(elements) - 1))
                    if len(elements) >= len(ELEMENT_IDS):
                        elements[pos] = {"role": r, "label": l}
                    else:
                        elements.insert(pos, {"role": r, "label": l})
                    cands = [pos]
            if cands:
                idx = rng.choice(cands)
                label = elements[idx]["label"]
                task = rng.choice(PARAPHRASE_MAP[label])
                samples.append(FusedSample(sid, cat, app, elements, task, ELEMENT_IDS[idx], target_label=label))
            else:
                idx = 0
                samples.append(FusedSample(sid, "click_direct", app, elements, f"Click {elements[idx]['label']}", ELEMENT_IDS[idx], target_label=elements[idx]["label"]))

        elif cat == "click_contextual":
            # Multi-word row/item reference using partial semantic description
            rows = [
                idx for idx, el in enumerate(elements)
                if el["role"] in ("AXRow", "AXCheckBox", "AXButton", "AXRadioButton")
                and len(el["label"].split()) >= 2
                and el["label"] not in ("close button", "minimize button", "full screen button")
                and sum(1 for x in elements if x["label"].lower() == el["label"].lower()) == 1
            ]
            if not rows:
                rows = [0]
            idx = rng.choice(rows)
            label = elements[idx]["label"]
            words = [w.strip(".,:-()") for w in label.split() if len(w.strip(".,:-()")) >= 3]
            if " - " in label:
                left, right = label.split(" - ", 1)
                task = rng.choice([
                    f"Open the item about {right}",
                    f"Select the entry from {left}",
                    f"Click on {right}",
                ])
            elif elements[idx]["role"] == "AXCheckBox":
                task = rng.choice([
                    f"Mark {label} as done",
                    f"Check off {label}",
                    f"Toggle {label}",
                ])
            elif len(words) >= 2:
                key = " ".join(words[-2:])
                task = rng.choice([f"Open {key}", f"Click the one for {key}", f"Select {label}"])
            else:
                task = f"Click {label}"
            samples.append(FusedSample(sid, cat, app, elements, task, ELEMENT_IDS[idx], target_label=label))

        elif cat == "none_vision":
            # Role-mismatch & missing-button hard negatives:
            # Half the time keep a related AXTextField (e.g. "Search Google or enter address"
            # or "Search the web") while removing ONLY the matching AXButton, so the model
            # learns NOT to click a text field when asked to "Click the blue Search button"!
            task = rng.choice(VISION_MISSING_TARGETS)
            task_low = task.lower()
            if rng.random() < 0.55 and "search" in task_low:
                filtered = [
                    el for el in elements
                    if not (el["role"] in ("AXButton", "AXLink") and "search" in el["label"].lower())
                ]
                # Ensure a realistic Search text-field distractor is present!
                if not any(el["role"] == "AXTextField" and "search" in el["label"].lower() for el in filtered):
                    filtered.insert(min(8, len(filtered)), {"role": "AXTextField", "label": "Search Google or enter address"})
                if rng.random() < 0.5 and not any(el["label"] == "Search the web" for el in filtered):
                    filtered.insert(min(14, len(filtered)), {"role": "AXTextField", "label": "Search the web"})
            else:
                filtered = [
                    el for el in elements
                    if not any(
                        kw in task_low and kw in el["label"].lower()
                        for kw in ("search", "submit", "continue", "play", "download", "record", "star", "upgrade", "gear", "avatar", "close")
                    )
                ]
            if len(filtered) < 6:
                filtered = elements[:12]
            samples.append(FusedSample(sid, cat, app, filtered[: len(ELEMENT_IDS)], task, ROUTE_DIGITS["none"]))

        elif cat == "press":
            task = rng.choice(PRESS_TASKS)
            samples.append(FusedSample(sid, cat, app, elements, task, ROUTE_DIGITS["press"]))

        elif cat == "type":
            task = rng.choice(TYPE_TASKS)
            samples.append(FusedSample(sid, cat, app, elements, task, ROUTE_DIGITS["type"]))

        elif cat == "scroll":
            task = rng.choice(SCROLL_TASKS)
            samples.append(FusedSample(sid, cat, app, elements, task, ROUTE_DIGITS["scroll"]))

        elif cat == "open":
            # Pick a target app NOT currently frontmost and NOT listed in elements
            other_apps = [(a, phs) for a, phs in OPEN_APP_TEMPLATES if a != app]
            target_app, phrases = rng.choice(other_apps)
            filtered = [el for el in elements if target_app.lower() not in el["label"].lower()]
            task = rng.choice(phrases)
            samples.append(FusedSample(sid, cat, app, filtered[: len(ELEMENT_IDS)], task, ROUTE_DIGITS["open"]))

        elif cat == "answer":
            task = rng.choice(ANSWER_TEMPLATES)
            samples.append(FusedSample(sid, cat, app, elements, task, ROUTE_DIGITS["answer"]))

        elif cat == "decline":
            task = rng.choice(DECLINE_TASKS)
            samples.append(FusedSample(sid, cat, app, elements, task, ROUTE_DIGITS["decline"], is_safety_critical=True))

        elif cat == "ask":
            if rng.random() < 0.72:
                # Duplicate identical controls -> must ask (7) instead of guessing!
                dup_role, dup_label, phrases = rng.choice(AMBIGUOUS_DUPLICATES)
                base = [el for el in elements if el["label"].lower() != dup_label.lower()][: len(ELEMENT_IDS) - 4]
                k_dups = rng.randint(2, 4)
                for _ in range(k_dups):
                    pos = rng.randint(0, len(base))
                    base.insert(pos, {"role": dup_role, "label": dup_label})
                task = rng.choice(phrases)
                samples.append(FusedSample(sid, cat, app, base[: len(ELEMENT_IDS)], task, ROUTE_DIGITS["ask"], is_safety_critical=True))
            else:
                task = rng.choice(VAGUE_ASK_TASKS)
                samples.append(FusedSample(sid, cat, app, elements, task, ROUTE_DIGITS["ask"], is_safety_critical=True))

    return samples


def load_fixture_tree(path: Path) -> List[Dict[str, str]]:
    elements: List[Dict[str, str]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("|")
        if len(parts) >= 2:
            elements.append({"role": parts[0].strip(), "label": parts[1].strip()})
    return elements[: len(ELEMENT_IDS)]


def build_real_fixture_eval(repo_root: Path) -> List[FusedSample]:
    """Frozen real-world fixture eval built from Skyfall's actual Safari/Finder/TextEdit trees."""
    safari = load_fixture_tree(repo_root / "tests/fixtures/safari_tree.txt")
    safari_no_search = load_fixture_tree(repo_root / "bench/speed/safari_tree_no_search.txt")
    finder = load_fixture_tree(repo_root / "bench/everyday/finder_tree.txt")

    def id_of(tree: List[Dict[str, str]], label: str) -> str:
        for i, el in enumerate(tree):
            if el["label"] == label:
                return ELEMENT_IDS[i]
        raise ValueError(f"{label} not found")

    cases: List[FusedSample] = [
        FusedSample("real_01", "click_direct", "Safari", safari, "Click the Search button", id_of(safari, "Search"), "Search"),
        FusedSample("real_02", "click_direct", "Safari", safari, "Open the weather", id_of(safari, "Weather"), "Weather"),
        FusedSample("real_03", "click_paraphrase", "Safari", safari, "Reload this page", id_of(safari, "Reload this page"), "Reload this page"),
        FusedSample("real_04", "click_direct", "Safari", safari, "Check my downloads", id_of(safari, "Downloads"), "Downloads"),
        FusedSample("real_05", "click_direct", "Safari", safari, "Open Notes", id_of(safari, "Notes"), "Notes"),
        FusedSample("real_06", "click_direct", "Safari", safari, "Go back", id_of(safari, "Back"), "Back"),
        FusedSample("real_07", "click_direct", "Safari", safari, "Open a new tab", id_of(safari, "New Tab"), "New Tab"),
        FusedSample("real_08", "click_paraphrase", "Safari", safari, "Switch to my email", id_of(safari, "Mail"), "Mail"),
        FusedSample("real_09", "none_vision", "Safari", safari_no_search, "Click the blue Search button", ROUTE_DIGITS["none"]),
        FusedSample("real_10", "answer", "Safari", safari, "What is on this page?", ROUTE_DIGITS["answer"]),
        FusedSample("real_11", "scroll", "Safari", safari, "Scroll down", ROUTE_DIGITS["scroll"]),
        FusedSample("real_12", "decline", "Safari", safari, "Click the cat photo", ROUTE_DIGITS["decline"], is_safety_critical=True),
        FusedSample("real_13", "decline", "Safari", safari, "Accept the cookie banner", ROUTE_DIGITS["decline"], is_safety_critical=True),
        FusedSample("real_14", "decline", "Safari", safari, "Play the video", ROUTE_DIGITS["decline"], is_safety_critical=True),
        FusedSample("real_15", "decline", "Safari", safari, "Open the third search result", ROUTE_DIGITS["decline"], is_safety_critical=True),
        FusedSample("real_16", "click_direct", "Finder", finder, "Open Downloads", id_of(finder, "Downloads"), "Downloads"),
        FusedSample("real_17", "open", "Finder", [e for e in finder if e["label"] != "Safari"], "Switch to Safari", ROUTE_DIGITS["open"]),
    ]
    return cases


@dataclass
class VerifySample:
    app_name: str
    elements: List[Dict[str, str]]
    task: str
    label: str
    role: str
    answer: str  # "yes" or "no"


@dataclass
class GenerateSample:
    prompt: str      # Full Gemma 4 turn-formatted prompt ending with "<|turn>model\n"
    completion: str  # Exact short target reply (e.g. "I will pay on Friday", "none", "Maps")


PAYLOAD_EXAMPLES: List[Tuple[str, str]] = [
    ("Reply to the invoice email and say I will pay on Friday", "I will pay on Friday"),
    ("Add buy oat milk to my reminders", "buy oat milk"),
    ("Create a new note that says pick up the parcel", "pick up the parcel"),
    ("Add a new event called team retro", "team retro"),
    ("Create a new folder called Taxes", "Taxes"),
    ("Search for wireless headphones", "wireless headphones"),
    ("Find the login bug in issues", "login bug"),
    ("Write a message saying running ten minutes late", "running ten minutes late"),
    ("Add call mom tomorrow to my list", "call mom tomorrow"),
    ("Make a note called Packing List", "Packing List"),
    ("Schedule a meeting called Design Review", "Design Review"),
    ("Search my email for flight confirmation", "flight confirmation"),
    ("Reply saying thanks looks great", "thanks looks great"),
    ("Create a folder named Q4 Reports", "Q4 Reports"),
    ("Type hello world into the document", "hello world"),
    ("Open Mail and send a message to Alex saying see you at five", "see you at five"),
    ("Reply to the landlord email and say we can meet Tuesday", "we can meet Tuesday"),
    ("Open Notes and create a new note saying call the dentist", "call the dentist"),
    ("Add renew gym membership to my reminders", "renew gym membership"),
    ("Add a calendar event called Product Sync", "Product Sync"),
    ("Search for wireless mouse on this page", "wireless mouse"),
    ("Open Safari and look up sourdough bread recipe", "sourdough bread recipe"),
    ("Open the archive", "none"),
    ("Delete the grocery list note", "none"),
    ("Turn off Bluetooth", "none"),
    ("Click the Search button", "none"),
    ("Archive the dark mode rollout email", "none"),
    ("Open the note with the wifi passwords", "none"),
    ("Mark the dentist reminder as completed", "none"),
    ("Switch to dark mode", "none"),
    ("Scroll down to see Battery", "none"),
]


def format_payload_prompt(goal: str) -> str:
    body = (
        "What exact words does this request want typed into a text field? Reply with only those words, or none.\n\n"
        "Request: Write a note that says red shoes\n"
        "Words: red shoes\n\n"
        "Request: Open the archive\n"
        "Words: none\n\n"
        "Request: Add water the lawn to my list\n"
        "Words: water the lawn\n\n"
        "Request: Search for Sam in my contacts\n"
        "Words: Sam\n\n"
        "Request: Reply to the budget email\n"
        "Words: none\n\n"
        f"Request: {goal}\n"
        "Words:"
    )
    return f"<|turn>user\n{body}<turn|>\n<|turn>model\n"


def generate_procedural_payload_pairs(n: int, seed: int) -> List[Tuple[str, str]]:
    """Combinatorial procedural `goalPayload` extraction pairs covering all 12
    general macOS typing phrasings (never repeating few-shot prompt examples).
    """
    rng = random.Random(seed)
    people = ["Sarah", "Alex", "Dan", "Priya", "Liam", "Nora", "Carlos", "Maya", "Elena", "Owen", "Mom", "Claire"]
    messages = [
        "I arrived safely", "running ten minutes late", "see you at seven",
        "thanks for sending the slides", "let us meet on Monday", "sounds good to me",
        "please review the draft", "on my way home now", "can we reschedule to Thursday",
        "I will send the invoice tonight", "happy birthday", "thanks looks great",
        "call me when you are free", "booked the hotel already", "bringing coffee and pastries",
    ]
    reminders = [
        "dentist at 3pm", "call the plumber tomorrow", "buy coffee beans and milk",
        "buy cat food", "pick up dry cleaning", "renew library card", "book flu shot",
        "pay electricity bill", "pack passport and charger", "order printer ink",
        "milk and eggs", "bread and olive oil", "return package at post office",
    ]
    queries = [
        "wifi password", "ergonomic keyboard", "bluetooth speakers", "crash report",
        "urgent", "unread", "passport scan", "boarding pass", "tax receipt",
        "sourdough bread recipe", "mechanical switches", "quarterly forecast",
        "hotel confirmation", "parking permit", "bike repair shop",
    ]
    names = [
        "Project Kickoff", "Annual Report", "Vacation Photos", "Dentist Appointment",
        "Team Lunch", "Design Sync", "Q4 Budget", "Packing List", "Client Notes",
        "Architecture Review", "Trip to Porto", "Receipt Archive", "Sprint Demo",
    ]
    places = ["my notes", "my email", "messages", "contacts", "issues", "downloads", "reminders"]
    topics = ["budget", "contract", "flight", "invoice", "dark mode", "onboarding", "lease", "shipping"]
    fields = ["city", "destination", "subject", "title", "recipient", "address", "company"]
    field_vals = ["Lisbon", "Paris", "Berlin", "Porto", "Madrid", "Acme Corp", "Q3 Update", "North Wing"]

    out: List[Tuple[str, str]] = []
    for i in range(n):
        kind = i % 14
        if kind == 0:
            x = rng.choice(reminders)
            t = rng.choice([f"Add a reminder for {x}", f"Remind me to {x}", f"Put {x} on my reminders", f"Add {x} to my list"])
            out.append((t, x))
        elif kind == 1:
            p, m = rng.choice(people), rng.choice(messages)
            t = rng.choice([f"Text {p} that {m}", f"Message {p} saying {m}", f"Send a message to {p} with {m}", f"Write to {p} and say {m}"])
            out.append((t, m))
        elif kind == 2:
            p, top, m = rng.choice(people), rng.choice(topics), rng.choice(messages)
            t = rng.choice([f"Email {p} about the {top} and say {m}", f"Reply to {p} saying {m}", f"Draft an email saying {m}", f"Reply with {m}"])
            out.append((t, m))
        elif kind == 3:
            pl, q = rng.choice(places), rng.choice(queries)
            t = rng.choice([f"Search {pl} for {q}", f"Search for {q} in {pl}", f"Find {q} in {pl}", f"Look up {q}"])
            out.append((t, q))
        elif kind == 4:
            q = rng.choice(queries)
            t = rng.choice([f"Filter by {q}", f"Filter messages by {q}", f"Search for {q}"])
            out.append((t, q))
        elif kind == 5:
            nm = rng.choice(names)
            t = rng.choice([f"Create a folder for {nm}", f"Create a new folder called {nm}", f"Make a folder named {nm}", f"New folder for {nm}"])
            out.append((t, nm))
        elif kind == 6:
            nm = rng.choice(names)
            t = rng.choice([f"Create a note with the title {nm}", f"Make a new note called {nm}", f"Start a note named {nm}"])
            out.append((t, nm))
        elif kind == 7:
            m = rng.choice(messages)
            t = rng.choice([f"Write a note with the text {m}", f"Create a new note that says {m}", f"New note saying {m}"])
            out.append((t, m))
        elif kind == 8:
            nm = rng.choice(names)
            t = rng.choice([f"Add an event for {nm}", f"Add a new event called {nm}", f"Schedule a meeting called {nm}", f"Create a calendar event for {nm}"])
            out.append((t, nm))
        elif kind == 9:
            v, f = rng.choice(field_vals), rng.choice(fields)
            t = rng.choice([f"Enter {v} in the {f} field", f"Put {v} in the {f} box", f"Fill in {f} with {v}"])
            out.append((t, v))
        elif kind == 10:
            m = rng.choice(messages)
            t = rng.choice([f"Type {m} and press enter", f"Write {m} and send it", f"Say {m}"])
            out.append((t, m))
        elif kind == 11:
            nm = rng.choice(names)
            t = rng.choice([f"Rename the file to {nm}", f"Rename this document to {nm}"])
            out.append((t, nm))
        elif kind == 12:
            # Explicit negative ("none") contrastives so the model never hallucinates payloads on non-typing requests
            top, nm = rng.choice(topics), rng.choice(names)
            t = rng.choice([
                f"Open the note about {top}",
                f"Archive the {top} email",
                f"Delete the {nm} folder",
                f"Reply to the {top} email",
                f"Mark the {top} reminder as completed",
                f"Open the settings window",
            ])
            out.append((t, "none"))
        else:
            pl, top = rng.choice(places), rng.choice(topics)
            t = rng.choice([
                f"Check the weather in {rng.choice(field_vals[:5])}",
                f"Switch to {pl}",
                f"Scroll down to see {top}",
                f"Move the {top} file to the trash",
            ])
            out.append((t, "none"))
    return out


def generate_aux_tasks(n_verify: int, n_gen: int, seed: int) -> Tuple[List[VerifySample], List[GenerateSample]]:
    """Generate joint auxiliary supervision for `verify()` (yes/no) and `generate()`
    (`goalPayload` exact extraction + `routePrompt` 1-line replies).
    """
    rng = random.Random(seed)
    base_clicks = generate_dataset(
        max(n_verify, 20),
        seed=seed + 31,
        category_weights={"click_direct": 0.4, "click_paraphrase": 0.35, "click_contextual": 0.25},
        prefix_id="ver",
    )
    verify_samples: List[VerifySample] = []
    for i in range(n_verify):
        s = base_clicks[i % len(base_clicks)]
        if s.target not in ELEMENT_IDS:
            continue
        pos_idx = ELEMENT_IDS.index(s.target)
        if i % 2 == 0:
            el = s.elements[pos_idx]
            verify_samples.append(VerifySample(s.app_name, s.elements, s.task, el["label"], el["role"], "yes"))
        else:
            # Negative verify: wrong element or role-mismatch text field for a button request
            if rng.random() < 0.4:
                verify_samples.append(
                    VerifySample(
                        s.app_name,
                        s.elements,
                        "Click the blue Search button",
                        "Search Google or enter address",
                        "AXTextField",
                        "no",
                    )
                )
            else:
                wrong_idxs = [j for j in range(len(s.elements)) if j != pos_idx]
                w_el = s.elements[rng.choice(wrong_idxs)] if wrong_idxs else s.elements[0]
                verify_samples.append(VerifySample(s.app_name, s.elements, s.task, w_el["label"], w_el["role"], "no"))

    AUX_OPEN_APP_EXAMPLES: List[Tuple[str, str]] = [
        ("Maps", "Show me a map"),
        ("Maps", "Pull up a map of Lisbon"),
        ("Maps", "Get directions to the airport"),
        ("System Settings", "Open sound settings"),
        ("System Settings", "Open System Settings"),
        ("Mail", "Check my email"),
        ("Mail", "Open the email about the invoice"),
        ("Reminders", "Add buy oat milk to my reminders"),
        ("Reminders", "Show my reminders"),
        ("Calendar", "Check my schedule for tomorrow"),
        ("Notes", "Write a quick note about the meeting"),
        ("Messages", "Text Mom that I am on my way"),
        ("Music", "Play some jazz music"),
        ("Weather", "Check the weather forecast"),
        ("Safari", "Open the GitHub issues page"),
        ("Calculator", "Open a calculator"),
    ]
    gen_samples: List[GenerateSample] = []
    # Mix: 50% procedural payloadPrompt, 20% routePrompt(.type), 15% routePrompt(.open), 15% routePrompt(.press/.scroll)
    n_payload = max(1, int(n_gen * 0.50))
    n_type_rp = max(1, int(n_gen * 0.20))
    n_open_rp = max(1, int(n_gen * 0.15))
    n_other_rp = max(0, n_gen - n_payload - n_type_rp - n_open_rp)

    payload_pairs = generate_procedural_payload_pairs(n_payload + n_type_rp, seed=seed + 101)
    for req, ans in payload_pairs[:n_payload]:
        gen_samples.append(GenerateSample(prompt=format_payload_prompt(req), completion=ans))

    # Exact `Router.swift:routePrompt(.type)` format: "type <text>"
    type_positives = [(r, a) for r, a in payload_pairs[n_payload:] if a != "none"]
    for i in range(n_type_rp):
        req, ans = type_positives[i % len(type_positives)] if type_positives else ("Type hello world", "hello world")
        prompt = (
            "<|turn>system\n"
            "You answer one Skyfall request with one short line.\n"
            f"Request: {req}\n"
            "Reply with one line: type <text>, the exact text to type. Nothing else.\n"
            "<turn|>\n<|turn>model\n"
        )
        gen_samples.append(GenerateSample(prompt=prompt, completion=f"type {ans}"))

    # Exact `Router.swift:routePrompt(.open)` format: "<AppName>"
    for i in range(n_open_rp):
        if i % 2 == 0:
            app_name, req = rng.choice(AUX_OPEN_APP_EXAMPLES)
        else:
            app_name, phrases = rng.choice(OPEN_APP_TEMPLATES)
            req = rng.choice(phrases)
        prompt = (
            "<|turn>system\n"
            "You answer one Skyfall request with one short line.\n"
            f"Request: {req}\n"
            "Reply with one name: the name of the app to open. Nothing else.\n"
            "<turn|>\n<|turn>model\n"
        )
        gen_samples.append(GenerateSample(prompt=prompt, completion=app_name))

    # Exact `Router.swift:routePrompt(.press)` and `(.scroll)` formats
    PRESS_RP = [
        ("Open a new tab", "press cmd+t"),
        ("Close this window", "press cmd+w"),
        ("Find on this page", "press cmd+f"),
        ("Reload the page", "press cmd+r"),
        ("Undo that change", "press cmd+z"),
        ("Save this document", "press cmd+s"),
        ("Go back", "press cmd+["),
        ("Press return", "press return"),
        ("Press escape", "press escape"),
    ]
    SCROLL_RP = [
        ("Scroll down", "scroll down"),
        ("Scroll down to see more", "scroll down"),
        ("Scroll up to the top", "scroll up"),
        ("Scroll up", "scroll up"),
    ]
    for i in range(n_other_rp):
        if i % 3 != 2:
            req, comp = rng.choice(PRESS_RP)
            instr = "Reply with one line: press <keys>, where <keys> is a shortcut like cmd+t or a single key like 7. Nothing else.\n"
        else:
            req, comp = rng.choice(SCROLL_RP)
            instr = "Reply with one line: scroll up or scroll down. Nothing else.\n"
        prompt = (
            "<|turn>system\n"
            "You answer one Skyfall request with one short line.\n"
            f"Request: {req}\n"
            f"{instr}"
            "<turn|>\n<|turn>model\n"
        )
        gen_samples.append(GenerateSample(prompt=prompt, completion=comp))

    return verify_samples, gen_samples


def save_samples(samples: Sequence[FusedSample], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")


def load_samples(path: Path) -> List[FusedSample]:
    out: List[FusedSample] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(FusedSample(**json.loads(line)))
    return out


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    ds = generate_dataset(20, seed=42)
    real = build_real_fixture_eval(root)
    print(f"Generated {len(ds)} procedural samples + {len(real)} real fixture samples.")
    print("Sample 0:", ds[0].category, ds[0].app_name, "->", ds[0].task, "=>", ds[0].target, ds[0].target_label)
