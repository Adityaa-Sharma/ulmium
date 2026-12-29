"""Tool calls: finds them in what a model writes, each family in its own format."""

import json
import re
import uuid

OPEN, CLOSE = "<tool_call>", "</tool_call>"
QUOTE = '<|"|>'  # around the strings of Gemma 4


class NotACall(ValueError):
    pass


def check_tools(tools) -> list[dict]:
    """Checks the tools of a request, and returns them."""
    if not isinstance(tools, list):
        raise ValueError("tools must be a list")
    for tool in tools:
        function = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(function, dict) or tool.get("type") != "function":
            raise ValueError('each tool must have the type "function" and a function')
        if not isinstance(function.get("name"), str) or not function["name"]:
            raise ValueError("each function needs a name")
        if not isinstance(function.get("parameters", {}), dict):
            raise ValueError("the parameters of a function must be a JSON schema")
    return tools


def with_objects(message: dict) -> dict:
    """Clients send the arguments of earlier calls back as a string, but templates want what is
    in it."""
    calls = message.get("tool_calls") if isinstance(message, dict) else None
    if not calls:
        return message
    if not isinstance(calls, list):
        raise ValueError("tool_calls must be a list")
    changed = []
    for call in calls:
        function = call.get("function") if isinstance(call, dict) else None
        if not isinstance(function, dict) or not isinstance(function.get("name"), str):
            raise ValueError("each of the tool_calls needs a function with a name")
        arguments = function.get("arguments") or {}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                raise ValueError("the arguments of a tool call are not valid JSON") from None
        if not isinstance(arguments, dict):
            raise ValueError("the arguments of a tool call must be a JSON object")
        changed.append({**call, "function": {**function, "arguments": arguments}})
    return {**message, "content": message.get("content") or "", "tool_calls": changed}


def _call(name, arguments) -> dict:
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    if not isinstance(name, str) or not name or not isinstance(arguments, dict):
        raise NotACall("a call needs a name and an object with arguments")
    function = {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}
    return {"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function", "function": function}


def _from_json(value) -> dict:
    if not isinstance(value, dict):
        raise NotACall("not an object")
    if isinstance(value.get("function"), dict):  # Llama copies this from the tools it is given
        value = value["function"]
    if "arguments" not in value and "parameters" not in value:
        raise NotACall("no arguments")
    return _call(value.get("name"), value.get("arguments", value.get("parameters")))


def _several(text: str, between: str) -> list[dict]:
    """JSON values one after the other.

    The template of Qwen2.5 shows a call with two braces by mistake, which some models copy."""
    decoder, at, calls = json.JSONDecoder(), 0, []
    while text[at:].strip(between + "}"):
        at = len(text) - len(text[at:].lstrip(between if not calls else between + "}"))
        at += text.startswith("{{", at)
        value, at = decoder.raw_decode(text, at)
        calls += [_from_json(v) for v in (value if isinstance(value, list) else [value])]
    return calls


def schema_types(schema) -> set[str]:
    """The types that a value may have, as far as that is easy to see."""
    if not isinstance(schema, dict):
        return set()
    kind = schema.get("type", [])
    found = {kind} if isinstance(kind, str) else set(kind)
    for name in ("anyOf", "oneOf"):
        for part in schema.get(name) or []:
            found |= schema_types(part)
    if not found and all(isinstance(v, str) for v in schema.get("enum", [0])):
        found = {"string"}
    return found


def _value(text: str, schema):
    """Reads a parameter in the format of Qwen3.5, which writes strings without quotes."""
    types = schema_types(schema)
    if types == {"string"}:
        return text
    try:
        # Some models write True and None as in Python.
        return json.loads(text.lower() if text in ("True", "False", "None", "Null") else text)
    except ValueError:
        return None if text == "None" and "null" in types else text


def _from_xml(text: str, tools: list[dict]) -> dict:
    match = re.fullmatch(r"\s*<function=([^>\n]+)>(.*?)(</function>)?\s*", text, re.DOTALL)
    if not match:
        raise NotACall("no function")
    name, body = match[1].strip(), match[2]
    properties = {}
    for tool in tools:
        if tool["function"]["name"] == name:
            properties = tool["function"].get("parameters", {}).get("properties") or {}
    # A value can contain anything but the end of a parameter on a line of its own.
    pattern = r"\s*<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>(?=\s*(?:<parameter=|$))"
    arguments, at = {}, 0
    while part := re.compile(pattern, re.DOTALL).match(body, at):
        key = part[1].strip()
        arguments[key] = _value(part[2], properties.get(key))
        at = part.end()
    if body[at:].strip():
        raise NotACall("something between the parameters")
    return _call(name, arguments)


class _Gemma:
    """Reads call:name{key:value,...}, in which strings stand between marks of their own."""

    def __init__(self, text: str):
        self.text, self.at = text, 0

    def call(self) -> dict:
        match = re.match(r"\s*call:([^{\s]+)\s*", self.text)
        if not match:
            raise NotACall("no function")
        self.at = match.end()
        arguments = self.value()
        if self.text[self.at :].strip():
            raise NotACall("something after the call")
        return _call(match[1], arguments)

    def _next(self, *wanted: str) -> str | None:
        """Skips space, and then the first of these that follows."""
        while self.text[self.at : self.at + 1].isspace():
            self.at += 1
        for word in wanted:
            if self.text.startswith(word, self.at):
                self.at += len(word)
                return word
        return None

    def _until(self, *ends: str) -> str:
        found = [i for i in (self.text.find(e, self.at) for e in ends) if i >= 0]
        if not found:
            raise NotACall("it is cut off")
        start, self.at = self.at, min(found)
        return self.text[start : self.at]

    def _string(self) -> str:
        text = self._until(QUOTE)
        self.at += len(QUOTE)
        return text

    def value(self):
        start = self._next(QUOTE, "{", "[")
        if start == QUOTE:
            return self._string()
        if not start:
            text = self._until(",", "}", "]").strip()
            try:
                return json.loads(text)
            except ValueError:
                return text
        found, end = ({}, "}") if start == "{" else ([], "]")
        if self._next(end):
            return found
        while True:
            if start == "{":
                key = self._string() if self._next(QUOTE) else self._until(":").strip()
                if not self._next(":"):
                    raise NotACall("a key without a value")
                found[key] = self.value()
            else:
                found.append(self.value())
            after = self._next(",", end)
            if after == end:
                return found
            if not after:
                raise NotACall("no comma")


# What stands before and after the calls of each format, and whether a call may end without that.
FORMATS = {
    "json": (OPEN, CLOSE),
    "xml": (OPEN, CLOSE),
    "gemma": ("<|tool_call>", "<tool_call|>"),
    "gpt-oss": (OPEN, CLOSE),
    "mistral": ("[TOOL_CALLS]", None),
    "llama": (None, None),
}


def read_calls(kind: str, text: str, tools: list[dict]) -> list[dict]:
    """Reads what stood between the marks. Raises ValueError if that is not a call."""
    if kind == "xml" and "<function=" in text:
        return [_from_xml(text, tools)]
    if kind == "gemma":
        return [_Gemma(text).call()]
    if kind == "gpt-oss":
        name, _, arguments = text.partition("\n")
        return [_call(name, arguments.strip() or "{}")]
    if kind == "mistral" and "[ARGS]" in text:  # newer models write name[ARGS]{...} instead
        calls = [part.partition("[ARGS]") for part in text.split("[TOOL_CALLS]")]
        return [_call(re.sub(r"\[CALL_ID\].*", "", n).strip(), a) for n, _, a in calls]
    calls = _several(text, " \n;" if kind == "llama" else " \n")
    if not calls:
        raise NotACall("nothing there")
    return calls


class Calls:
    """Separates tool calls from the rest of an answer, in text as it arrives.

    A call comes out once it is complete. What looks like one but is not stays in the text.
    The marks around calls must arrive whole, as Detokenizer returns them.
    """

    def __init__(self, kind: str, tools: list[dict]):
        self.kind, self.tools = kind, tools
        self.open, self.close = FORMATS[kind]
        self.count = 0
        self._held = ""
        self._inside = False
        self._space = ""

    def add(self, piece: str, final: bool = False) -> tuple[str, list[dict]]:
        """Returns the new text and the new calls."""
        self._held += piece
        if self.kind == "llama":
            return self._whole_answer(final)
        out, calls = "", []
        while self._held:
            if not self._inside:
                before, mark, self._held = self._held.partition(self.open)
                out += before
                if not mark:
                    break
                self._inside = True
            end = self._held.find(self.close) if self.close else -1
            if end < 0 and not final:
                break
            text = self._held if end < 0 else self._held[:end]
            rest = "" if end < 0 else self._held[end + len(self.close) :]
            try:
                calls += read_calls(self.kind, text, self.tools)
            except ValueError:
                out += self.open + self._held[: len(self._held) - len(rest)]
            self._inside, self._held = False, rest
        self.count += len(calls)
        return self._without_space(out, final), calls

    def _whole_answer(self, final: bool) -> tuple[str, list[dict]]:
        """Llama 3 marks its calls only by writing nothing else."""
        text = self._held.lstrip()
        if text.startswith("<|python_tag|>"):
            text = text.removeprefix("<|python_tag|>").lstrip()
        if not final and not self._inside and (not text or text.startswith("{")):
            return "", []
        whole, self._held = self._held, ""
        if final and text.startswith("{") and not self._inside:
            try:
                calls = read_calls(self.kind, text, self.tools)
            except ValueError:
                pass
            else:
                self.count += len(calls)
                return "", calls
        self._inside = True  # this is plain text, whatever comes
        return whole, []

    def _without_space(self, text: str, final: bool) -> str:
        """Holds back space at the end, which only counts if text follows and not a call."""
        text = self._space + text
        shown = text.rstrip()
        self._space = text[len(shown) :]
        if final and not self.count:
            shown += self._space
        return shown
