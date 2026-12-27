"""`wasm_module`: a Rust cdylib built for wasm32-unknown-unknown, whatever the host.

Fat LTO, like Cargo's `wasm` profile (`lto = true`): the module the tests load is
the size of the one npm ships. Only the wasm32 configuration pays for it.
"""

_LTO = "@rules_rust//rust/settings:lto"

def _wasm32_impl(_settings, _attr):
    return {
        "//command_line_option:platforms": str(Label("//bazel:wasm32")),
        _LTO: "fat",
    }

_wasm32 = transition(
    implementation = _wasm32_impl,
    inputs = [],
    outputs = [
        "//command_line_option:platforms",
        _LTO,
    ],
)

def _wasm_module_impl(ctx):
    wasm = [f for f in ctx.attr.lib[0][DefaultInfo].files.to_list() if f.extension == "wasm"]
    if len(wasm) != 1:
        fail("{} must build exactly one .wasm file, got {}".format(ctx.attr.lib[0].label, wasm))
    out = ctx.actions.declare_file(ctx.label.name)
    ctx.actions.symlink(output = out, target_file = wasm[0])
    return [DefaultInfo(files = depset([out]), runfiles = ctx.runfiles([out]))]

wasm_module = rule(
    implementation = _wasm_module_impl,
    doc = "Builds `lib` (a rust_shared_library) for wasm32 and outputs its module as <name>.",
    attrs = {
        "lib": attr.label(cfg = _wasm32, mandatory = True),
    },
)
