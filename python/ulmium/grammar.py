"""Grammars for answers: JSON that follows a schema, and tool calls in the format of a model.

They are written for llguidance, in its kind of Lark. <[5]> is the token with the number 5.
"""

import json
import re

from .tools import CLOSE, OPEN, QUOTE, schema_types

# Models like to indent JSON. But some would write spaces forever if they could.
SPACE = r"[ \t\n\r]{1,40}"
JSON = {"type": "object"}  # any JSON object
EMPTY = {"type": "object", "properties": {}, "additionalProperties": False}
# The keys that say something about a type. A schema can have those of several.
KEYS = {
    "string": {"minLength", "maxLength", "pattern", "format"},
    "number": {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"},
    "array": {"items", "minItems", "maxItems", "prefixItems", "uniqueItems", "contains"},
    "object": {"properties", "required", "additionalProperties", "patternProperties"},
}
KEYS["integer"] = KEYS["number"]
NOTES = {"title", "description", "default", "examples", "$comment", "deprecated", "strict"}


class GuideError(ValueError):
    pass


def literal(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)


def json_rule(schema: dict) -> str:
    """The JSON texts that follow a schema."""
    # Options of llguidance would let a schema ignore parts of itself.
    schema = {**schema, "x-guidance": {"whitespace_pattern": SPACE}}
    try:
        return f"%json {json.dumps(schema)}"
    except (TypeError, ValueError) as error:
        raise GuideError(f"the schema is not valid JSON: {error}") from None


def resolve(schema, root: dict) -> dict:
    """Follows a reference to another part of the same schema."""
    seen = 0
    while isinstance(schema, dict) and "$ref" in schema:
        parts = str(schema["$ref"]).split("/")
        target, seen = root, seen + 1
        for part in parts[1:]:
            target = target.get(part) if isinstance(target, dict) else None
        if parts[0] != "#" or target is None or seen > 20:
            raise GuideError(f"cannot follow the reference {schema['$ref']}")
        schema = target
    if schema is True:
        return {}
    if not isinstance(schema, dict):
        raise GuideError("a part of the schema is not an object")
    return schema


class Rules:
    """Collects the rules of a grammar. Each starts with this prefix."""

    def __init__(self, prefix: str, token):
        """token gives the number of a special token."""
        self.prefix, self.token = prefix, token
        self.lines: list[str] = []
        self.known: dict[str, str] = {}

    def mark(self, text: str) -> str:
        return f"<[{self.token(text)}]>"

    def add(self, rule: str, options: str = "") -> str:
        name = f"{self.prefix}{len(self.lines)}"
        self.lines.append(f"{name}{options}: {rule}")
        return name

    # ------------------------------------------------------------ Qwen3.5 and later

    def xml_text(self) -> str:
        return self.add("/(?s:.*)/", '[suffix="\\n</parameter>\\n"]')

    def xml_value(self, schema: dict, root: dict) -> str:
        """A value and what ends it. Strings have no quotes there."""
        end = literal("\n</parameter>\n")
        found = resolve(schema, root)
        values = found.get("enum", [found["const"]] if "const" in found else [])
        if values and all(isinstance(v, str) for v in values):
            return self.add(f"({' | '.join(literal(v) for v in values)}) {end}")
        if "string" in schema_types(found) or not schema_types(found):
            if limits := set(found) & {"pattern", "format", "minLength", "maxLength"}:
                raise GuideError(f"{sorted(limits)} are not supported for tools of this model")
            return self.xml_text()
        shared = {k: root[k] for k in ("$defs", "definitions") if k in root}
        return self.add(f"{self.add(json_rule({**shared, **schema}))} {end}")

    def xml_arguments(self, schema: dict) -> str:
        properties, required = self._properties(schema, schema)
        if self._takes_anything(schema):
            return self.any_xml_arguments()
        parts = []
        for key, value in properties.items():
            part = f"{literal(f'<parameter={key}>' + chr(10))} {self.xml_value(value, schema)}"
            parts.append(part if key in required else f"({part})?")
        return " ".join(parts) or '""'

    def any_xml_arguments(self) -> str:
        return f'("<parameter=" /[^>\\n]+/ ">\\n" {self.xml_text()})*'

    # ------------------------------------------------------------ Gemma 4

    def gemma_text(self, inside: str = "(?s:.*)") -> str:
        return f"{self.mark(QUOTE)} /{inside}/ {self.mark(QUOTE)}"

    def any_gemma_value(self) -> str:
        if "" not in self.known:
            self.known[""] = name = f"{self.prefix}any"
            number = self.add(json_rule({"type": "number"}))
            key = "/[A-Za-z0-9_.-]+/"
            simple = f'{self.gemma_text()} | {number} | "true" | "false" | "null"'
            self.lines += [
                f'{name}: {simple} | "[" ({name} ("," {name})*)? "]" | {name}_object',
                f'{name}_object: "{{" ({key} ":" {name} ("," {key} ":" {name})*)? "}}"',
            ]
        return self.known[""]

    @staticmethod
    def _takes_anything(schema: dict) -> bool:
        return "properties" not in schema and schema.get("additionalProperties") is not False

    def _properties(self, schema: dict, root: dict) -> tuple[dict, set]:
        properties, required = schema.get("properties") or {}, schema.get("required") or []
        if not isinstance(properties, dict) or not isinstance(required, list):
            raise GuideError("properties must be an object, and required a list")
        for key in properties:
            if not re.fullmatch(r"[\w .$-]+", key):
                raise GuideError(f"the name {key!r} is not supported for tools of this model")
        return properties | {k: {} for k in required if k not in properties}, set(required)

    def gemma_value(self, schema, root: dict) -> str:
        if isinstance(schema, dict) and "$ref" in schema:
            ref = str(schema["$ref"])
            if ref not in self.known:  # it may be a part of itself
                self.known[ref] = f"{self.prefix}ref{len(self.known)}"
                rule = self.gemma_value(resolve(schema, root), root)
                self.lines.append(f"{self.known[ref]}: {rule}")
            return self.known[ref]
        schema = {k: v for k, v in resolve(schema, root).items() if k not in NOTES}
        kinds = schema.get("type")
        if "enum" in schema or "const" in schema:
            values = schema.get("enum", [schema.get("const")])
            texts = [
                f"{self.mark(QUOTE)} {literal(v)} {self.mark(QUOTE)}"
                if isinstance(v, str) and v
                else self.gemma_text("(?s:.{0})")
                if v == ""
                else literal(json.dumps(v))
                for v in values
            ]
            if not values or any(isinstance(v, (dict, list)) for v in values):
                raise GuideError("only simple values are supported in an enum")
            return self.add(" | ".join(texts))
        for name in ("anyOf", "oneOf"):
            if name in schema:
                if set(schema) - {name}:
                    raise GuideError(f"{name} next to other keys is not supported for this model")
                return self.add(" | ".join(self.gemma_value(s, root) for s in schema[name]))
        if isinstance(kinds, list):
            one = [self.gemma_value({**schema, "type": k}, root) for k in kinds]
            return self.add(" | ".join(one))
        if kinds is None and "properties" in schema:
            kinds = "object"
        if kinds not in (*KEYS, "boolean", "null", None):
            raise GuideError(f"invalid type: {kinds}")
        if kinds:
            others = set().union(*KEYS.values()) - KEYS.get(kinds, set())
            schema = {k: v for k, v in schema.items() if k not in others}
        if kinds in ("integer", "number"):
            return self.add(json_rule(schema))
        known = {"type", "$defs", "definitions", "minLength", "maxLength", "items", "minItems"}
        known |= {"maxItems", "properties", "required", "additionalProperties"}
        if more := set(schema) - (known if kinds else {"$defs", "definitions"}):
            raise GuideError(f"{sorted(more)} are not supported for tools of this model")
        if kinds is None:
            return self.any_gemma_value()
        if kinds == "boolean":
            return self.add('"true" | "false"')
        if kinds == "null":
            return self.add('"null"')
        if kinds == "string":
            least, most = schema.get("minLength", 0), schema.get("maxLength", "")
            return self.add(self.gemma_text(f"(?s:.{{{least},{most}}})"))
        if kinds == "array":
            item = self.gemma_value(schema.get("items", {}), root)
            least, most = schema.get("minItems", 0), schema.get("maxItems")
            if most == 0:
                return self.add('"[]"')
            more = f"{{{max(least - 1, 0)},{most - 1 if most else ''}}}"
            some = f'{item} ("," {item}){more}'
            return self.add(f'"[" {some if least else f"({some})?"} "]"')
        return self.gemma_object(schema, root)

    def gemma_object(self, schema: dict, root: dict) -> str:
        properties, required = self._properties(schema, root)
        if self._takes_anything(schema) and not properties:
            self.any_gemma_value()
            return f"{self.prefix}any_object"
        # Gemma writes them in the order of the alphabet, as its template does.
        keys = sorted(properties, key=str.lower)
        rest = {True: '""', False: '""'}  # what may follow, as the first one or not
        for key in reversed(keys):
            value = self.gemma_value(properties[key], root)
            now = {}
            for first in (True, False):
                one = f"{literal(('' if first else ',') + key + ':')} {value} {rest[False]}"
                now[first] = self.add(one if key in required else f"{one} | {rest[first]}")
            rest = now
        return self.add(f'"{{" {rest[True]} "}}"')


def one_call(kind: str, function: dict, index: int, token, strict: bool) -> list[str]:
    """The rules for calls of one function. The first is the whole call after its first mark.

    Unless strict, its arguments only need to have the right format.
    """
    name = function["name"]
    if not re.fullmatch(r"[\w.-]+", name):
        raise GuideError(f"the function name {name!r} is not supported")
    schema = function.get("parameters") or EMPTY
    if schema.get("type", "object") != "object":
        raise GuideError("the parameters of a function must be an object")
    schema = {**schema, "type": "object"}
    strict = strict or schema == EMPTY
    rules = Rules(f"f{index}_", token)
    rules.lines.append("")
    if kind == "xml":
        arguments = rules.xml_arguments(schema) if strict else rules.any_xml_arguments()
        before, after = f"\n<function={name}>\n", "</function>\n"
        call = f"{literal(before)} {arguments} {literal(after)} {rules.mark(CLOSE)}"
    elif kind == "gemma":
        arguments = rules.gemma_object(schema if strict else JSON, schema)
        call = f"{literal(f'call:{name}')} {arguments} {rules.mark('<tool_call|>')}"
    else:
        arguments = rules.add(json_rule(schema if strict else JSON))
        if kind == "gpt-oss":
            form = f'(" "? {rules.mark("<|constrain|>")} "json" | " json")?'
            to = literal(f" to=functions.{name}")
            call = f"{to} {form} {rules.mark('<|message|>')} {arguments}"
        elif kind == "mistral" and token("[ARGS]") is not None:
            call = f"{literal(name)} {rules.mark('[ARGS]')} {arguments}"
        else:
            key = "parameters" if kind == "llama" else "arguments"
            before = literal(f'{{"name": "{name}", "{key}": ')
            call = f'{before} {arguments} "}}"'
            if kind == "json":
                call = f'"\\n" {call} "\\n" {rules.mark(CLOSE)}'
    rules.lines[0] = f"f{index}_: {call}"
    return rules.lines


def first_mark(kind: str) -> str | None:
    """The special token before a call."""
    marks = {"gemma": "<|tool_call>", "mistral": "[TOOL_CALLS]", "json": OPEN, "xml": OPEN}
    return marks.get(kind)


def calls(kind: str, functions: list[list[str]], token, many: bool) -> list[str]:
    """Rules for a call of any of these functions, from one_call: "call" with its first mark, and
    "body" without that."""
    names = " | ".join(lines[0].partition(":")[0] for lines in functions)
    lines = [line for lines in functions for line in lines]
    body = f"({names})"
    if kind == "mistral" and token("[ARGS]") is None:  # these write a list of calls
        more = f' (", " {body})*' if many else ""
        body = f'" "? "[" {body}{more} "]"'
    mark = first_mark(kind)
    return [f"call: {f'<[{token(mark)}]> ' if mark else ''}body", f"body: {body}", *lines]
