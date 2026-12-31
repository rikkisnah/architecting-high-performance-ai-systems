#!/usr/bin/env python3
# #ai-assisted with OCA/OpenAI Model with human supervision
"""Merge log files from several sources into one timeline, earliest event first.

    merge_timeline.py NAME=FILE [NAME=FILE ...]

Each line of each file must start with an ISO 8601 timestamp, as written by
`journalctl -o short-iso-precise --utc`. Lines without one are skipped and
counted on stderr. All clocks must be synchronized, or the order means nothing.
"""
import sys
from datetime import datetime, timezone


def parse_line(line):
    """Return (timestamp, message) for one log line, or None if it has no timestamp."""
    stamp, _, message = line.strip().partition(" ")
    try:
        when = datetime.fromisoformat(stamp)
    except ValueError:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return when.astimezone(timezone.utc), message


def read_events(name, lines):
    """Return ([(timestamp, name, message)], skipped_count) for one source."""
    events, skipped = [], 0
    for line in lines:
        parsed = parse_line(line)
        if parsed is None:
            skipped += 1
        else:
            events.append((parsed[0], name, parsed[1]))
    return events, skipped


def merge(sources):
    """Merge {name: lines} into one list of events sorted by time."""
    merged, skipped = [], 0
    for name, lines in sources.items():
        events, missed = read_events(name, lines)
        merged.extend(events)
        skipped += missed
    return sorted(merged, key=lambda event: event[0]), skipped


def format_event(event, width):
    when, name, message = event
    return "%s  %s  %s" % (when.strftime("%H:%M:%S.%f")[:-3], name.ljust(width), message)


def load_sources(arguments):
    sources = {}
    for argument in arguments:
        name, separator, path = argument.partition("=")
        if not separator:
            sys.exit("expected NAME=FILE, got %r" % argument)
        with open(path, encoding="utf-8", errors="replace") as handle:
            sources[name] = handle.readlines()
    return sources


def main(arguments):
    if not arguments:
        sys.exit(__doc__)
    sources = load_sources(arguments)
    events, skipped = merge(sources)
    width = max(len(name) for name in sources)
    for event in events:
        print(format_event(event, width))
    if skipped:
        print("skipped %d lines without a timestamp" % skipped, file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1:])
