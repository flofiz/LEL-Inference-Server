"""Unit and wiring tests for deterministic HTML table post-correction."""

import asyncio
import base64
import hashlib
import importlib.util
from itertools import cycle
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
MAIN_PY = SRC_DIR / "main.py"
DEMO_HTML = Path(__file__).resolve().parents[1] / "demo-lettres-en-lumieres.html"


@pytest.fixture(autouse=True)
def _prepend_src(monkeypatch):
    monkeypatch.syspath_prepend(str(SRC_DIR))


def _make_12col_census_table(tbody_rows_html: str) -> str:
    thead = (
        "<thead><tr>"
        "<th>Noms</th><th>Prénoms</th><th>Âge</th><th>Professions</th>"
        "<th>Garçons</th><th>Hommes mariés</th><th>Veufs</th>"
        "<th>Filles</th><th>Femmes mariées</th><th>Veuves</th>"
        "<th>Nationalités</th><th>Observations</th>"
        "</tr></thead>"
    )
    return f"<table>{thead}<tbody>{tbody_rows_html}</tbody></table>"


def _row_12(cells: list[str]) -> str:
    assert len(cells) == 12
    xs = [60 + i * 75 for i in range(12)]
    tds = []
    for i, val in enumerate(cells):
        if val:
            tds.append(f'<td><span coord="{xs[i]},200,{xs[i] + 55},220,0">{val}</span></td>')
        else:
            tds.append("<td></td>")
    return "<tr>" + "".join(tds) + "</tr>"


def test_non_table_html_is_untouched():
    from processing.table_postcorrect import postcorrect_html_fragment

    raw = '<p><span coord="10,20,200,40,0">Simple paragraphe</span></p>'
    corrected, stats = postcorrect_html_fragment(raw)
    assert corrected == raw
    assert stats == {"changed": False, "tables": 0}


def test_fixes_census_semantics_age_in_checkbox_femme_and_tfoot_dups():
    from processing.table_postcorrect import postcorrect_html_fragment

    rows = "".join([
        _row_12(["Dupont", "Jean", "34", "Cultivateur", "", "1", "", "", "", "", "Fr", ""]),
        # Age with unit landed in Hommes mariés checkbox while Age is empty
        _row_12(["Dupont", "Pierre", "", "Domestique", "", "16 ans", "", "", "", "", "Fr", ""]),
        # Relation landed in Age while Observations is empty
        _row_12(["Martin", "Marie", "femme du précédent", "", "", "", "", "", "1", "", "Fr", ""]),
        # Child (< 14) checked as Hommes mariés instead of Garçons
        _row_12(["Martin", "Louis", "5", "", "", "1", "", "", "", "", "Fr", ""]),
    ])
    tfoot = (
        '<tfoot><tr><td><span coord="50,900,120,920,0">Totaux</span></td>'
        '<td><span coord="50,900,120,920,0">Totaux</span></td>'
        '<td colspan="10"><span coord="400,900,450,920,0">4</span></td></tr></tfoot>'
    )
    html = (
        '<table><thead><tr>'
        "<th>Noms</th><th>Prénoms</th><th>Âge</th><th>Professions</th>"
        "<th>Garçons</th><th>Hommes mariés</th><th>Veufs</th>"
        "<th>Filles</th><th>Femmes mariées</th><th>Veuves</th>"
        "<th>Nationalités</th><th>Observations</th>"
        f"</tr></thead><tbody>{rows}</tbody>{tfoot}</table>"
    )
    corrected, stats = postcorrect_html_fragment(html)
    assert stats["changed"] is True
    assert stats["semantics_repaired"] == 1
    # Row 2: '16 ans' moved to Age (col 2), checkbox (col 5) cleared, Profession preserved in col 3
    assert (
        '<td><span coord="435,200,490,220,0">16 ans</span></td>'
        '<td><span coord="285,200,340,220,0">Domestique</span></td>'
        '<td></td><td></td><td></td>'
    ) in corrected
    assert "femme du précédent" in corrected
    # Observations col (last) got 'femme du précédent', Age (col 2) cleared
    assert '<td><span coord="135,200,190,220,0">Marie</span></td><td></td><td></td>' in corrected
    # Child Louis (age 5) moved check from Hommes mariés (col 5) to Garçons (col 4)
    assert '<td><span coord="210,200,265,220,0">5</span></td><td></td><td><span coord="435,200,490,220,0">1</span></td><td></td>' in corrected
    # Duplicate coord sibling removed in tfoot (Wait: colspan sum adjusted by grid repair or dedup removes dup span)
    assert corrected.count("Totaux") == 1


def test_detect_vertical_rulings_with_skewed_synthetic_pil_image():
    from processing.table_postcorrect import _detect_vertical_rulings, postcorrect_html_fragment

    w, h = 800, 600
    canvas = np.full((h, w, 3), (235, 228, 212), dtype=np.uint8)
    expected_fracs = [0.15, 0.35, 0.55, 0.80]
    for fx in expected_fracs:
        x_top = int(round(fx * w))
        x_bot = int(round(fx * w + np.tan(np.deg2rad(-2.0)) * (h * 0.80)))
        cv2.line(canvas, (x_top, int(0.08 * h)), (x_bot, int(0.92 * h)), (40, 35, 30), thickness=3)

    img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    rulings = _detect_vertical_rulings(img, angle_deg=-2.0)
    assert len(rulings) >= 4
    detected_x_norm = [r[0] for r in rulings]
    for fx in expected_fracs:
        target = fx * 1000.0
        assert any(abs(dx - target) < 25.0 for dx in detected_x_norm)

    html = _make_12col_census_table(_row_12(["A", "B", "10", "", "1", "", "", "", "", "", "", ""]))
    _, stats = postcorrect_html_fragment(html, crop_image=img)
    assert stats["n_rulings"] >= 4


def test_reprojects_shifted_row_and_merges_ase_orphan():
    from processing.table_postcorrect import postcorrect_html_fragment

    clean_rows = "".join(
        _row_12(["Durand", f"Paul{i}", "25", "Ouvrier", "1", "", "", "", "", "", "Fr", ""])
        for i in range(4)
    )
    # Row missing its Profession <td> entirely (only 11 cells), placing 'Fr' in col 9 instead of 10
    shifted = (
        "<tr>"
        '<td><span coord="60,200,115,220,0">Petit</span></td>'
        '<td><span coord="135,200,190,220,0">Luc</span></td>'
        '<td><span coord="210,200,265,220,0">28</span></td>'
        '<td><span coord="360,200,415,220,0">1</span></td>'
        "<td></td><td></td><td></td><td></td><td></td>"
        '<td><span coord="810,200,865,220,0">Fr</span></td>'
        "<td></td></tr>"
    )
    corrected, stats = postcorrect_html_fragment(_make_12col_census_table(clean_rows + shifted))
    assert stats["changed"] is True
    assert stats["grid_repaired"] == 1
    # Every <tbody> row now has 12 columns cleanly aligned
    tbody_part = corrected.split("<tbody>", 1)[1].split("</tbody>", 1)[0]
    for tr in re.findall(r"<tr>(.*?)</tr>", tbody_part):
        assert len(re.findall(r"<td\b", tr)) == 12

    # ASE orphan continuation (>10 rows, >=15 cols, trailing single non-numeric cell at col >= 10)
    ase_head = "<thead><tr>" + "".join(f"<th>C{c}</th>" for c in range(16)) + "</tr></thead>"
    ase_rows = "".join(
        "<tr>" + "".join(
            f'<td><span coord="{10 + c * 60},{100 + r * 20},{55 + c * 60},{115 + r * 20},0">'
            f'{"provisoire" if c == 12 else ("X" if c == 0 else "")}</span></td>'
            if (c in (0, 12)) else "<td></td>"
            for c in range(16)
        ) + "</tr>"
        for r in range(11)
    )
    orphan = (
        "<tr>" + "".join(
            '<td><span coord="730,360,775,375,0">RTJM</span></td>' if c == 12 else "<td></td>"
            for c in range(16)
        ) + "</tr>"
    )
    ase_out, ase_stats = postcorrect_html_fragment(f"<table>{ase_head}<tbody>{ase_rows}{orphan}</tbody></table>")
    assert ase_stats["ase_rows_merged"] == 1
    assert "provisoire RTJM" in ase_out


def test_stream_html_fragments_postcorrect_emits_replace_before_done():
    from processing import html_output

    dirty_html = _make_12col_census_table(
        _row_12(["Dupont", "Pierre", "", "Domestique", "", "16 ans", "", "", "", "", "Fr", ""])
    )
    clean_p = '<p><span coord="10,20,100,40,0">Sans tableau</span></p>'

    async def gen_table():
        mid = len(dirty_html) // 2
        yield SimpleNamespace(outputs=[SimpleNamespace(text="```html\n" + dirty_html[:mid], finish_reason=None)], request_id="r0")
        yield SimpleNamespace(outputs=[SimpleNamespace(text=dirty_html[mid:] + "\n```", finish_reason="stop")], request_id="r0")

    async def gen_plain():
        yield SimpleNamespace(outputs=[SimpleNamespace(text=clean_p, finish_reason="stop")], request_id="r1")

    pages = [{"offsetX": 0, "width": 600, "height": 900}, {"offsetX": 600, "width": 600, "height": 900}]
    img = Image.new("RGB", (600, 900), color=(240, 235, 220))
    events = asyncio.run(asyncio.wait_for(
        _collect(html_output.stream_html_fragments(
            {"imageWidth": 1200, "imageHeight": 900}, pages, [gen_table(), gen_plain()],
            postcorrect=True, crop_images=[img, img],
        )),
        timeout=10,
    ))
    kinds = [(e["type"], e.get("pageIndex")) for e in events]
    assert kinds[0] == ("metadata", None)
    assert ("replace", 0) in kinds
    assert ("replace", 1) not in kinds  # clean non-table page does not emit replace
    assert kinds.index(("replace", 0)) < kinds.index(("done", 0))
    rep = next(e for e in events if e["type"] == "replace")
    assert '<td><span coord="435,200,490,220,0">16 ans</span></td><td><span' in rep["html"]
    assert rep["postCorrection"]["changed"] is True
    assert kinds[-1] == ("complete", None)


async def _collect(agen):
    return [json.loads(line) async for line in agen]


def test_engine_transcribe_html_postcorrect_stream_and_nonstream(monkeypatch):
    if importlib.util.find_spec("shapely") is None:
        monkeypatch.setitem(
            sys.modules,
            "processing.postprocessing",
            SimpleNamespace(
                postprocess_line=None,
                postprocess_output=None,
                add_metadata=None,
                bounding_box_to_polygon=None,
                offset_polygon=None,
                rescale_coords=None,
            ),
        )
    from inference.engine import HTREngine
    from templates.tasks.HTML import HTML_PROMPT

    dirty_html = _make_12col_census_table(
        _row_12(["Dupont", "Pierre", "", "Domestique", "", "16 ans", "", "", "", "", "Fr", ""])
    )
    img = Image.new("RGB", (400, 600), color=(240, 235, 220))

    def get_inputs(contents, tokenizer, prompt, system, **options):
        yield {"multi_modal_data": {"image": [img]}}, (1000 / 400, 1000 / 600), 0

    ids = cycle(("crop-0", "crop-0-stream"))
    monkeypatch.setitem(sys.modules, "processing.preprocessing", SimpleNamespace(get_inputs=get_inputs))
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", SimpleNamespace(
        RequestOutputKind=SimpleNamespace(FINAL_ONLY="final", DELTA="delta"),
        SamplingParams=lambda **kwargs: kwargs,
    ))
    monkeypatch.setitem(sys.modules, "vllm.utils", SimpleNamespace(random_uuid=lambda: next(ids)))

    async def generate(inputs, params, request_id):
        yield SimpleNamespace(outputs=[SimpleNamespace(text=f"```html\n{dirty_html}\n```", finish_reason="stop")])

    async def read_image(request):
        return b"img", {"imageWidth": 400, "imageHeight": 600, "model": "qwen"}

    htr = HTREngine.__new__(HTREngine)
    htr.enable_thinking = False
    htr.image_settings = {"patch_size": 32, "max_patches": 3072}
    htr.html_prompt = HTML_PROMPT
    htr._read_image = read_image
    htr.engine = SimpleNamespace(
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=32_768)),
        get_tokenizer=lambda: None,
        generate=generate,
    )

    resp = asyncio.run(htr.transcribe_html(None, stream=False, postcorrect=True))
    body = json.loads(resp.body)
    assert body["pages"][0]["postCorrection"]["changed"] is True
    assert '<td><span coord="435,200,490,220,0">16 ans</span></td><td><span' in body["pages"][0]["html"]

    stream_resp = asyncio.run(htr.transcribe_html(None, stream=True, postcorrect=True))
    assert stream_resp.media_type == "application/x-ndjson"

    async def read_stream():
        return [json.loads(chunk) async for chunk in stream_resp.body_iterator]

    stream_events = asyncio.run(read_stream())
    assert any(e.get("type") == "replace" and e.get("pageIndex") == 0 for e in stream_events)


def test_main_registers_postcorrect_routes():
    source = MAIN_PY.read_text(encoding="utf-8")
    assert '@app.post("/transcribe/html/postcorrect")' in source
    assert '@app.post("/transcribe/html/postcorrect/stream")' in source
    assert "postcorrect=True" in source


def test_demo_html_postcorrect_checkbox_js_and_viewer_csp():
    html = DEMO_HTML.read_text(encoding="utf-8")
    assert 'id="post-correct"' in html
    assert "https://lel.cotedor.fr/transcribe/html/postcorrect/stream" in html
    assert '"replace"' in html

    # Check the embedded CSP sha256 hash inside portableViewerShell still matches its inline script
    m_shell = re.search(r'const portableViewerShell = ("(?:\\.|[^"\\])*");', html)
    assert m_shell is not None
    shell = json.loads(m_shell.group(1))
    m_csp = re.search(r"script-src 'sha256-([^']+)'", shell)
    m_script = re.search(r"<script>(.*?)</script>", shell, flags=re.S)
    assert m_csp is not None and m_script is not None
    expected_sha = base64.b64encode(hashlib.sha256(m_script.group(1).encode("utf-8")).digest()).decode("ascii")
    assert m_csp.group(1) == expected_sha, "portableViewerShell CSP sha256 mismatch!"

    node = shutil.which("node")
    if node:
        scripts = re.findall(r"<script>(.*?)</script>", html, flags=re.S)
        assert len(scripts) == 2
        check_js = (
            "const vm = require('vm');\n"
            + "\n".join(f"new vm.Script({json.dumps(s)});" for s in scripts)
        )
        subprocess.run([node, "-e", check_js], check=True)

        # Verify runtime routing in openPortableTranscription for postCorrect=false vs true
        fn_start = scripts[0].index("const publicStream = ")
        fn_end = scripts[0].index("function portablePage(")
        portable_head = scripts[0][fn_start:fn_end]
        runtime_check = f"""
const calledUrls = [];
class FormData {{ constructor() {{ this.fields = []; }} append(k, v) {{ this.fields.push([k, v]); }} }}
const location = {{ origin: 'https://lel.cotedor.fr' }};
async function fetch(url, opts) {{
  calledUrls.push(url);
  return {{ ok: true, headers: {{ get: () => 'application/x-ndjson' }} }};
}}
{portable_head}
(async () => {{
  await openPortableTranscription('file', null, {{ singlePage: false, postCorrect: false }});
  await openPortableTranscription('file', null, {{ singlePage: true, postCorrect: true }});
  console.log(JSON.stringify(calledUrls));
}})();
"""
        proc = subprocess.run([node, "-e", runtime_check], capture_output=True, text=True, check=True)
        assert json.loads(proc.stdout) == ["/transcribe/html/stream", "/transcribe/html/postcorrect/stream"]


def test_demo_relay_handles_replace_event(monkeypatch):
    from email.message import Message

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    monkeypatch.syspath_prepend(scripts_dir)
    import demo_transcription_html

    class Response:
        def __enter__(self):
            self.headers = Message()
            self.headers["Content-Type"] = "application/x-ndjson"
            return self

        def __exit__(self, *args):
            pass

        def __iter__(self):
            events = [
                {"type": "metadata", "imageWidth": 100, "imageHeight": 100,
                 "pages": [{"pageIndex": 0, "offsetX": 0, "width": 100, "height": 100}]},
                {"type": "delta", "pageIndex": 0,
                 "html": '<table><tr><td coord="1,2,3,4,0">Avant</td></tr></table>'},
                {"type": "replace", "pageIndex": 0,
                 "html": '<table><tr><td coord="1,2,3,4,0">Après</td></tr></table>'},
                {"type": "done", "pageIndex": 0, "finishReason": "stop"},
                {"type": "complete"},
            ]
            yield from (json.dumps(event).encode() + b"\n" for event in events)

    monkeypatch.setattr(demo_transcription_html, "urlopen", lambda req, timeout: Response())
    times = iter((1.0, 1.2))
    monkeypatch.setattr(demo_transcription_html, "monotonic", lambda: next(times))
    out = list(demo_transcription_html.transcribe(b"\x89PNG\r\n\x1a\n", "image/png"))
    replaced = [ev for ev in out if ev["type"] == "page" and "Après" in ev["fragment"]]
    assert len(replaced) >= 1
    assert "Après" in out[-1]["html"]
    assert "Avant" not in out[-1]["html"]


def test_merges_multiline_thead_continuation_rows_and_excess_fragments():
    from processing.table_postcorrect import _check_section_grid, _parse_dom, postcorrect_html_fragment

    # Multi-line wrapped header spilled into an extra continuation <tr> + split extra <th>s
    html = (
        "<table><thead>"
        "<tr>"
        '<th colspan="2"><span coord="40,50,150,70,0">DÉSIGNATION</span></th>'
        '<th rowspan="3"><span coord="180,50,260,80,0">NOMS</span></th>'
        '<th rowspan="3"><span coord="290,50,370,80,0">PRÉNOMS</span></th>'
        "</tr>"
        "<tr>"
        '<th rowspan="2"><span coord="45,85,90,95,0">des</span></th>'
        '<th rowspan="2"><span coord="45,96,90,106,0">quartiers</span></th>'
        '<th rowspan="2"><span coord="105,85,150,95,0">des</span></th>'
        '<th rowspan="2"><span coord="105,96,150,106,0">rues</span></th>'
        "</tr>"
        "<tr>"
        '<th><span coord="45,108,90,118,0">ou hameaux</span></th>'
        '<th><span coord="105,108,150,118,0">dans les villes</span></th>'
        "</tr>"
        "<tr>"
        '<th><span coord="55,125,75,135,0">1</span></th>'
        '<th><span coord="115,125,135,135,0">2</span></th>'
        '<th><span coord="210,125,230,135,0">3</span></th>'
        '<th><span coord="320,125,340,135,0">4</span></th>'
        "</tr>"
        "</thead><tbody>"
        '<tr><td><span coord="45,200,90,220,0">Minot</span></td>'
        '<td><span coord="105,200,150,220,0">Rue Basse</span></td>'
        '<td><span coord="180,200,260,220,0">Dupont</span></td>'
        '<td><span coord="290,200,370,220,0">Jean</span></td></tr>'
        "</tbody></table>"
    )
    corrected, stats = postcorrect_html_fragment(html)
    assert stats["changed"] is True
    dom = _parse_dom(corrected)
    th = dom.find("thead")
    ok, w, _ = _check_section_grid(th)
    assert ok is True and w == 4
    th_text = " ".join(c.get_text(" ", strip=True) for c in th.find_all("th"))
    assert "des quartiers ou hameaux" in th_text
    assert "des rues dans les villes" in th_text


def test_trims_colliding_long_rowspan_using_expanded_tbody_width():
    from processing.table_postcorrect import _check_section_grid, _parse_dom, postcorrect_html_fragment

    # Row 0 opens rowspan=10 on col 0 & col 1 (full height=6), but Row 3 starts a new village in col 0/1!
    rows = [
        '<tr><td rowspan="10"><span coord="40,180,95,200,0">Minot</span></td>'
        '<td rowspan="10"><span coord="110,180,175,200,0">Chazy</span></td>'
        '<td><span coord="200,180,270,200,0">Dupont</span></td>'
        '<td><span coord="300,180,370,200,0">Jean</span></td></tr>',
        '<tr><td><span coord="200,210,270,230,0">Dupont</span></td><td><span coord="300,210,370,230,0">Paul</span></td></tr>',
        '<tr><td><span coord="200,240,270,260,0">Dupont</span></td><td><span coord="300,240,370,260,0">Luc</span></td></tr>',
        # Row 3 collides with over-predicted rowspan=10 from row 0
        '<tr><td><span coord="40,270,95,290,0">Chermes</span></td>'
        '<td><span coord="110,270,175,290,0">Ferme</span></td>'
        '<td><span coord="200,270,270,290,0">Martin</span></td>'
        '<td><span coord="300,270,370,290,0">Anne</span></td></tr>',
        '<tr><td><span coord="40,300,95,320,0">Chermes</span></td><td><span coord="110,300,175,320,0">Ferme</span></td>'
        '<td><span coord="200,300,270,320,0">Martin</span></td><td><span coord="300,300,370,320,0">Rose</span></td></tr>',
    ]
    html = (
        "<table><thead><tr>"
        '<th><span coord="40,80,95,100,0">Lieu</span></th>'
        '<th><span coord="110,80,175,100,0">Rue</span></th>'
        '<th><span coord="200,80,270,100,0">Nom</span></th>'
        '<th><span coord="300,80,370,100,0">Prénom</span></th>'
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )
    corrected, stats = postcorrect_html_fragment(html)
    assert stats["changed"] is True
    dom = _parse_dom(corrected)
    tb = dom.find("tbody")
    ok, w, _ = _check_section_grid(tb)
    assert ok is True and w == 4
    first_cells = tb.find("tr").find_all("td")
    assert first_cells[0].get("rowspan") == "3"
    assert first_cells[1].get("rowspan") == "3"


def test_collapses_option2_rowspan_continuations_in_postcorrect_engine_and_json(monkeypatch):
    import asyncio
    import json
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    from processing.html_json import _collapse_rowspan_continuations_in_structure
    from processing.table_postcorrect import _check_section_grid, _parse_dom, collapse_rowspan_continuations, postcorrect_html_fragment
    from inference.engine import HTREngine
    from templates.tasks.HTML import HTML_PBD_PROMPT

    raw_opt2 = (
        "```html\n"
        "<table><thead><tr>"
        '<th><span coord="40,80,95,100,0">Lieu</span></th>'
        '<th><span coord="200,80,270,100,0">Nom</span></th>'
        '<th><span coord="300,80,370,100,0">Prénom</span></th>'
        "</tr></thead><tbody>"
        '<tr><td><span coord="40,180,95,200,0">Minot</span></td>'
        '<td><span coord="200,180,270,200,0">Dupont</span></td>'
        '<td><span coord="300,180,370,200,0">Jean</span></td></tr>'
        '<tr><td rowspan="0"></td>'
        '<td><span coord="200,210,270,230,0">Dupont</span></td>'
        '<td><span coord="300,210,370,230,0">Paul</span></td></tr>'
        '<tr><td rowspan="0"></td>'
        '<td><span coord="200,240,270,260,0">Dupont</span></td>'
        '<td><span coord="300,240,370,260,0">Luc</span></td></tr>'
        "</tbody></table>\n```"
    )
    collapsed = collapse_rowspan_continuations(raw_opt2)
    assert collapsed.startswith("```html\n") and collapsed.endswith("\n```")
    assert 'rowspan="0"' not in collapsed
    dom = _parse_dom(collapsed)
    tb = dom.find("tbody")
    ok, w, _ = _check_section_grid(tb)
    assert ok is True and w == 3
    assert tb.find("tr").find("td").get("rowspan") == "3"

    # postcorrect_html_fragment must also collapse rowspan="0" before grid checking
    pc, st = postcorrect_html_fragment(raw_opt2)
    assert st["changed"] is True and 'rowspan="0"' not in pc
    assert _parse_dom(pc).find("tbody").find("tr").find("td").get("rowspan") == "3"

    # Non-Option2 tables remain untouched
    plain_html = '<table><tbody><tr><td rowspan="2"><span coord="1,2,3,4,0">A</span></td></tr><tr><td></td></tr></tbody></table>'
    assert collapse_rowspan_continuations(plain_html) == plain_html

    # engine.transcribe_html compiles Option 2 even when postcorrect=False (batch + stream)
    monkeypatch.setitem(sys.modules, "processing.preprocessing", SimpleNamespace(
        get_inputs=lambda *a, **k: [({"id": 0}, (1.0, 1.0), 0)]
    ))
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", SimpleNamespace(
        RequestOutputKind=SimpleNamespace(FINAL_ONLY="final", DELTA="delta"),
        SamplingParams=lambda **kwargs: kwargs,
    ))
    monkeypatch.setitem(sys.modules, "vllm.utils", SimpleNamespace(random_uuid=lambda: "req-opt2"))

    async def generate(inputs, params, request_id):
        yield SimpleNamespace(outputs=[SimpleNamespace(text=raw_opt2, finish_reason="stop")])

    async def read_image(request):
        return b"img", {"imageWidth": 400, "imageHeight": 600, "model": "qwen"}

    htr = HTREngine.__new__(HTREngine)
    htr.enable_thinking = False
    htr.image_settings = {"patch_size": 32, "max_patches": 3072}
    htr.html_prompt = HTML_PBD_PROMPT
    htr._read_image = read_image
    htr.engine = SimpleNamespace(
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=32_768)),
        get_tokenizer=lambda: None,
        generate=generate,
    )
    resp = asyncio.run(htr.transcribe_html(None, stream=False, postcorrect=False))
    body = json.loads(resp.body)
    assert 'rowspan="0"' not in body["pages"][0]["html"]
    assert 'rowspan="3"' in body["pages"][0]["html"]

    stream_resp = asyncio.run(htr.transcribe_html(None, stream=True, postcorrect=False))
    async def read_stream():
        return [json.loads(chunk) async for chunk in stream_resp.body_iterator]
    events = asyncio.run(read_stream())
    replaces = [e for e in events if e.get("type") == "replace"]
    assert len(replaces) == 1 and 'rowspan="3"' in replaces[0]["html"]

    # Structure JSON collapse
    children = [
        {"tag": "table", "children": [
            {"tag": "tbody", "children": [
                {"tag": "tr", "children": [{"tag": "td", "children": ["Minot"]}, {"tag": "td", "children": ["Dupont"]}]},
                {"tag": "tr", "children": [{"tag": "td", "attrs": {"rowspan": "0"}}, {"tag": "td", "children": ["Martin"]}]},
            ]}
        ]}
    ]
    _collapse_rowspan_continuations_in_structure(children)
    trs = children[0]["children"][0]["children"]
    assert trs[0]["children"][0]["attrs"]["rowspan"] == "2"
    assert len(trs[1]["children"]) == 1
