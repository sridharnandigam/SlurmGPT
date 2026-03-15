from __future__ import annotations

import shlex
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class CommandContext:
    app: object
    raw_input: str
    args: list[str]


CommandHandler = Callable[[CommandContext], None]


@dataclass
class CommandNode:
    name: str
    help_text: str | None = None
    handler: CommandHandler | None = None
    aliases: set[str] = field(default_factory=set)
    children: dict[str, "CommandNode"] = field(default_factory=dict)

    def command(
        self,
        name: str,
        *,
        help_text: str | None = None,
        handler: CommandHandler | None = None,
        aliases: tuple[str, ...] = (),
    ) -> "CommandNode":
        node = CommandNode(name=name, help_text=help_text, handler=handler, aliases=set(aliases))
        self.children[name.lower()] = node
        for alias in aliases:
            self.children[alias.lower()] = node
        return node

    def unique_children(self) -> list["CommandNode"]:
        seen: set[int] = set()
        nodes: list[CommandNode] = []
        for node in self.children.values():
            identity = id(node)
            if identity in seen:
                continue
            seen.add(identity)
            nodes.append(node)
        return sorted(nodes, key=lambda item: item.name)


class CommandRouter:
    def __init__(self) -> None:
        self._root = CommandNode(name="")

    def command(
        self,
        name: str,
        *,
        help_text: str | None = None,
        handler: CommandHandler | None = None,
        aliases: tuple[str, ...] = (),
    ) -> CommandNode:
        return self._root.command(
            name,
            help_text=help_text,
            handler=handler,
            aliases=aliases,
        )

    def dispatch(self, app: object, raw_input: str) -> bool:
        if not raw_input.startswith("/"):
            return False

        command_line = raw_input[1:].strip()
        if not command_line:
            self._call_app(app, "write_line", "Enter a command after '/'. Try `/help`.")
            return True

        try:
            tokens = shlex.split(command_line)
        except ValueError as exc:
            self._call_app(app, "write_line", f"Invalid command syntax: {exc}")
            return True

        node = self._root
        consumed = 0
        for token in tokens:
            child = node.children.get(token.lower())
            if child is None:
                break
            node = child
            consumed += 1

        args = tokens[consumed:]
        if node is self._root:
            self._call_app(app, "write_line", "Unknown command. Type `/help` for available commands.")
            return True

        if args and node.children:
            self._call_app(
                app,
                "write_line",
                f"Unknown subcommand for `/{self._command_path(tokens[:consumed])}`. Type `/help` for available commands.",
            )
            return True

        if node.handler is not None:
            node.handler(CommandContext(app=app, raw_input=raw_input, args=args))
            return True

        if node.children:
            self._call_app(app, "write_line", self.describe_node(node, prefix=tokens[:consumed]))
            return True

        self._call_app(app, "write_line", f"`/{self._command_path(tokens[:consumed])}` is not executable.")
        return True

    def help_text(self) -> str:
        return self.describe_node(self._root, prefix=[])

    def describe_node(self, node: CommandNode, *, prefix: list[str]) -> str:
        lines = ["Commands:"]
        for child in node.unique_children():
            command = "/" + self._command_path(prefix + [child.name])
            summary = child.help_text or "No description."
            lines.append(f"  {command:<18} {summary}")
        return "\n".join(lines)

    @staticmethod
    def _call_app(app: object, method_name: str, *args: object) -> None:
        method = getattr(app, method_name)
        method(*args)

    @staticmethod
    def _command_path(parts: list[str]) -> str:
        return " ".join(parts)
