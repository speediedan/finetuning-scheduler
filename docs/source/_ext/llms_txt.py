# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Publishes ``llms.txt``, the usage guide for coding agents, with the documentation it links to.

``docs/source/llms.txt`` is written by hand. The build replaces ``{docs}`` in it with the address of the version being
built, so each version's file links to that version's pages, and refuses a link to a page or anchor the build did not write.
"""

import re
from pathlib import Path

from sphinx.errors import ExtensionError


def write_llms_txt(app, exception):
    if exception is not None or app.builder.name != "html":
        return
    text = (Path(app.srcdir) / "llms.txt").read_text(encoding="utf-8")
    links = re.findall(r"\{docs\}([^)#\s]+)(?:#([^)\s]+))?", text)
    missing = []
    for page, anchor in links:
        html = Path(app.outdir) / page
        if not html.is_file() or (anchor and f'id="{anchor}"' not in html.read_text(encoding="utf-8")):
            missing.append(f"{page}#{anchor}" if anchor else page)
    if missing or not links:
        raise ExtensionError(f"docs/source/llms.txt links to pages or anchors this build did not write: {missing or 'no links'}")
    base = app.config.html_baseurl.rstrip("/") + "/"
    (Path(app.outdir) / "llms.txt").write_text(text.replace("{docs}", base), encoding="utf-8")


def setup(app):
    app.connect("build-finished", write_llms_txt)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
