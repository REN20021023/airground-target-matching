"""Bounded, explicit reader for Griffin's indent=4 annotation export framing.

The outer array and its object boundaries must have the exporter's line
layout (LF or CRLF). The standard decoder still checks the entire object,
including unselected rows and fields. There is no format detection or fallback.
Only the caller's successful EOF, digest and coverage checks qualify results.
"""
from hashlib import sha256
import json
from math import isfinite
import re


GRIFFIN_EXPORT_LAYOUT = 'griffin-indent4'
_STRUCTURAL = re.compile(rb'["\\{}\[\]]')


def _unique_pairs(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError('duplicate decoded JSON key')
    return row


def _finite_float(text):
    value = float(text)
    if not isfinite(value):
        raise ValueError('nonfinite JSON number')
    return value


def _reject_constant(text):
    raise ValueError(f'nonfinite JSON constant: {text}')


_DECODER = json.JSONDecoder(object_pairs_hook=_unique_pairs, parse_float=_finite_float,
                            parse_constant=_reject_constant)


def _decode_object(raw):
    # Cap nesting before invoking JSONDecoder; scan only punctuation rather
    # than stepping through every byte of whitespace, strings and numbers.
    depth, in_string, escaped_position = 0, False, -1
    for match in _STRUCTURAL.finditer(raw):
        position = match.start()
        char = raw[position]
        if in_string:
            if position == escaped_position:
                continue
            if char == 92:
                escaped_position = position + 1
            elif char == 34:
                in_string = False
        elif char == 34:
            in_string = True
        elif char in b'{[':
            depth += 1
            if depth > 64:
                raise ValueError('JSON nesting limit exceeded')
        else:
            if char in b'}]':
                depth -= 1
    row = _DECODER.decode(raw.decode('utf-8', errors='strict'))
    if type(row) is not dict:
        raise ValueError('annotation record must be a JSON object')
    if b'\\u' in raw:  # An escaped lone surrogate can survive JSONDecoder.
        pending = [row]
        while pending:
            value = pending.pop()
            if type(value) is str:
                value.encode('utf-8', errors='strict')
            elif type(value) is dict:
                pending.extend(value.keys())
                pending.extend(value.values())
            elif type(value) is list:
                pending.extend(value)
    return row


class GriffinAnnotationArrayStream:
    """Accept bounded binary chunks; emitted records remain provisional until finish."""

    def __init__(self, *, max_bytes, max_record_bytes, max_records):
        for value, low, high in ((max_bytes, 0, 105_512_973), (max_record_bytes, 1, 1_048_576),
                                 (max_records, 0, 1_000_000)):
            if type(value) is not int or not low <= value <= high:
                raise ValueError('invalid stream limit')
        self._max_bytes = max_bytes
        self._max_record_bytes = max_record_bytes
        self._max_records = max_records
        self._received, self._count = 0, 0
        self._hash = sha256()
        self._partial, self._object = bytearray(), bytearray()
        self._state, self._complete = 'start', False

    def _record_bytes(self, part):
        if len(self._object) + len(part) > self._max_record_bytes:
            raise ValueError('record byte limit exceeded')
        self._object.extend(part)

    def _line_fragment(self, part):
        if self._state == 'end':
            if part.strip(b' \t\r'):
                raise ValueError('trailing data after JSON array')
            return
        # Four spaces and a possible comma/CR can lie outside the object.
        if len(self._partial) + len(part) > self._max_record_bytes + 6:
            raise ValueError('line exceeds the bounded export record width')
        self._partial.extend(part)

    def _end_object(self, comma):
        if self._count >= self._max_records:
            raise ValueError('record count limit exceeded')
        raw = bytes(self._object)
        envelope = {'record': _decode_object(raw), 'record_index': self._count,
                    'raw_sha256': sha256(raw).hexdigest()}
        self._count += 1
        self._object.clear()
        self._state = 'next' if comma else 'close'
        return envelope

    def _line(self, raw, newline):
        mark = raw.removesuffix(b'\r')
        state = self._state
        if state == 'object':
            if mark in (b'    }', b'    },'):
                self._record_bytes(b'    }')
                return self._end_object(mark.endswith(b','))
            self._record_bytes(raw + newline)
        elif state == 'start' and mark == b'[':
            self._state = 'first'
        elif (state == 'start' and mark == b'[]') or (state in ('first', 'close') and mark == b']'):
            self._state = 'end'
        elif state in ('first', 'next') and mark == b'    {':
            self._record_bytes(raw[4:] + newline)
            self._state = 'object'
        elif state in ('first', 'next') and mark in (b'    {}', b'    {},'):
            self._record_bytes(b'{}')
            return self._end_object(mark.endswith(b','))
        elif state == 'end':
            if raw.strip(b' \t\r'):
                raise ValueError('trailing data after JSON array')
        else:
            raise ValueError('invalid Griffin indent=4 annotation array framing')
        return None

    def feed(self, chunk):
        if self._complete or type(chunk) is not bytes or not 0 < len(chunk) <= 65536:
            raise ValueError('invalid annotation stream state or chunk size')
        self._received += len(chunk)
        if self._received > self._max_bytes:
            raise ValueError('total byte limit exceeded')
        self._hash.update(chunk)
        pieces = chunk.split(b'\n')
        for part in pieces[:-1]:
            if self._partial:
                self._line_fragment(part)
                part = bytes(self._partial)
                self._partial.clear()
            row = self._line(part, b'\n')
            if row is not None:
                yield row
        self._line_fragment(pieces[-1])

    def finish(self):
        if self._partial:
            self._line(bytes(self._partial), b'')
            self._partial.clear()
        if self._complete or self._state != 'end':
            raise ValueError('missing closing annotation array or stream already complete')
        self._complete = True

    def receipt(self):
        if not self._complete:
            raise ValueError('no complete annotation stream receipt')
        return dict(received_sha256=self._hash.hexdigest(), bytes_received=self._received, records_parsed=self._count)
