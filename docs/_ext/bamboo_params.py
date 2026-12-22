"""``.. bamboo-params:: <kind>`` lists the core's parameter names for a model kind.

The list is read from ``bamboo.param_names`` at build time, so the documentation
cannot drift from what the core accepts.
"""

from __future__ import annotations

from docutils import nodes
from docutils.parsers.rst import Directive
from sphinx.application import Sphinx

import bamboo


class BambooParams(Directive):
    """Render the parameter names of one model kind as an inline literal list."""

    required_arguments = 1

    def run(self) -> list[nodes.Node]:
        kind = self.arguments[0]
        para = nodes.paragraph()
        for i, name in enumerate(bamboo.param_names(kind)):
            if i:
                para += nodes.Text(", ")
            para += nodes.literal(text=name)
        return [para]


def setup(app: Sphinx) -> dict[str, object]:
    app.add_directive("bamboo-params", BambooParams)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
