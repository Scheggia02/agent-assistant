"""Linux helper run by system Python so Gio can use the desktop's D-Bus session."""

import sys

from gi.repository import Gio, GLib  # pyright: ignore[reportMissingImports]

_PORTAL = "org.freedesktop.portal.Desktop"
_PATH = "/org/freedesktop/portal/desktop"
_INTERFACE = "org.freedesktop.portal.GlobalShortcuts"
_ACTION = "push-to-talk"


def _request(bus, method: str, arguments) -> dict:
    """Subscribe before calling the portal so even an immediate response is received."""
    loop = GLib.MainLoop()
    result = {}

    def response(connection, sender, path, interface, name, parameters):
        if path == handle:
            status, values = parameters.unpack()
            if status == 0:
                result.update(values)
            loop.quit()

    subscription = bus.signal_subscribe(
        _PORTAL,
        "org.freedesktop.portal.Request",
        "Response",
        None,
        None,
        Gio.DBusSignalFlags.NONE,
        response,
    )
    reply = bus.call_sync(
        _PORTAL, _PATH, _INTERFACE, method, arguments, None, Gio.DBusCallFlags.NONE, -1, None
    )
    (handle,) = reply.unpack()
    loop.run()
    bus.signal_unsubscribe(subscription)
    if not result:
        sys.exit("Desktop shortcut request cancelled.")
    return result


def _main() -> None:
    bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
    options = {"session_handle_token": GLib.Variant("s", "agent_assistant")}
    session = _request(bus, "CreateSession", GLib.Variant("(a{sv})", (options,)))["session_handle"]
    loop = GLib.MainLoop()

    def event(connection, sender, path, interface, name, parameters):
        args = parameters.unpack()
        if path == session and name == "Closed":
            loop.quit()
        elif name in ("Activated", "Deactivated") and args[:2] == (session, _ACTION):
            print("press" if name == "Activated" else "release", flush=True)

    bus.signal_subscribe(_PORTAL, _INTERFACE, None, _PATH, None, Gio.DBusSignalFlags.NONE, event)
    bus.signal_subscribe(
        _PORTAL,
        "org.freedesktop.portal.Session",
        "Closed",
        session,
        None,
        Gio.DBusSignalFlags.NONE,
        event,
    )
    bus.connect("closed", lambda *_: loop.quit())
    shortcut = {
        "description": GLib.Variant("s", "Agent Assistant · Hold to talk"),
        "preferred_trigger": GLib.Variant("s", "CTRL+ALT+space"),
    }
    args = GLib.Variant("(oa(sa{sv})sa{sv})", (session, [(_ACTION, shortcut)], "", {}))
    bindings = dict(_request(bus, "BindShortcuts", args)["shortcuts"])
    if _ACTION not in bindings:
        sys.exit("No push-to-talk shortcut was assigned.")
    trigger = bindings[_ACTION].get("trigger_description", "Assigned by desktop")
    print("ready", " ".join(trigger.split()), flush=True)
    loop.run()


if __name__ == "__main__":
    _main()
