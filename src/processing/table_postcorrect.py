"""Deterministic post-correction for PBD HTML tables using image grid detection, PBD coords, and census semantics."""
from __future__ import annotations

from html import escape
from html.parser import HTMLParser
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
import unicodedata

import cv2
import numpy as np
from PIL import Image

_COORD_RE = re.compile(
    r"^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*$"
)
_AGE_UNIT_RE = re.compile(
    r"^\s*(?:env\.?\s*)?\d+(?:[.,]\d+)?\s*(?:ans?|a\.?|mois|m\.?|jours?|j\.?|semaines?)\b",
    re.IGNORECASE,
)
_WIFE_REL_RE = re.compile(
    r"\b(femme\s+du\s+pr[eé]c[eé]dent|f\.?e\.?\s+du\s+pr[eé]c[eé]dent|sa\s+femme|son\s+[eé]pouse)\b",
    re.IGNORECASE,
)
_OPEN_FENCE_RE = re.compile(r"\A(\s*```html[ \t]*\r?\n)", re.IGNORECASE)
_CLOSE_FENCE_RE = re.compile(r"((?:\r?\n)[ \t]*```[ \t]*(?:\r?\n)*)\Z")
_CHECK_MARKS = frozenset({"1", "'", "I", "/", "|"})
_NOISE_CIVIL = frozenset({"0", ".", "-", "—"})
_VOID_TAGS = frozenset({"br", "hr", "img", "input", "meta", "link"})

_MALE_PRENOMS = frozenset({
    "abel", "achille", "adam", "adhemar", "adrien", "adolphe", "aime", "alain",
    "albert", "alcide", "alexandre", "alexis", "alfred", "allain", "alphonse",
    "amand", "ambroise", "amedee", "anatole", "andre", "ange", "anselme",
    "antoine", "antonin", "aristide", "armand", "arnaud", "arnold", "arsene",
    "arthur", "aubin", "auguste", "augustin", "augvuste", "aurelien",
    "baptiste", "barthelemy", "basile", "bastien", "baudouin", "benjamin",
    "benoit", "bernard", "bertrand", "blaise", "boris", "bruno",
    "camille", "casimir", "celestin", "cesar", "charles", "christian",
    "christophe", "claudius", "clement", "clovis", "constant", "constantin",
    "corneille", "cyprien", "cyril", "cyrille",
    "damien", "daniel", "david", "denis", "desire", "didier", "dieudonne",
    "dominique", "donatien", "dorian",
    "edgard", "edmond", "edouard", "eduardo", "elie", "eloi", "emile", "emilien",
    "emmanuel", "enrique", "ernest", "etienne", "eugene", "eusebe", "evariste",
    "fabien", "fausto", "felicien", "felix", "ferdinand", "ferdinando", "fernand",
    "fiacre", "firmin", "flavien", "florent", "florian", "fortunat", "francois",
    "francis", "francisque", "frederic", "fulbert",
    "gabriel", "gaetan", "gaspard", "gaston", "gauthier", "geoffroy",
    "george", "georges", "gerard", "germain", "gervais", "gilbert", "gilles",
    "godefroy", "gonzague", "gregoire", "guillaume", "gustave", "guy",
    "hector", "henri", "henry", "herbert", "hercule", "hermann", "herve",
    "hilaire", "hippolyte", "honore", "horace", "hubert", "hugues", "hyacinthe",
    "ignace", "irenee", "isaac", "isidore", "ivan",
    "jacob", "jacques", "jean", "jean-baptiste", "jean-paul", "jeremie",
    "jerome", "joachim", "joseph", "jules", "julien", "juste", "justin", "kleber",
    "ladislas", "lambert", "laurent", "lazare", "leandre", "leo", "leon",
    "leonard", "leonce", "leopold", "louis", "luc", "lucas", "lucien", "ludovic",
    "makhtar", "marc", "marcel", "marcelin", "marcellin", "mario", "marius",
    "martial", "martin", "mathieu", "mathurin", "matthieu", "maurice", "max",
    "maxime", "maximilien", "medard", "melchior", "michel", "modeste", "moise",
    "morice", "napoleon", "narcisse", "nathan", "nestor", "nicolas", "noel", "norbert",
    "octave", "odilon", "olivier", "omer", "onesime", "oscar", "oswald",
    "pascal", "patrice", "paul", "paulin", "philbert", "philibert", "philippe",
    "pierre", "placide", "polycarpe", "prosper", "quentin",
    "raoul", "raphael", "raymond", "regis", "remi", "remy", "rene",
    "richard", "robert", "roch", "rodolphe", "roger", "roland", "romain",
    "salomon", "samuel", "sebastien", "seraphin", "serge", "severe", "severin",
    "simeon", "simon", "stanislas", "stephane", "sulpice", "sylvestre", "sylvain",
    "tancrede", "theobald", "theodore", "theophile", "thibault", "thierry",
    "thomas", "timothee", "toussaint", "tristan", "ulysse", "urbain",
    "valentin", "valere", "valery", "victor", "vincent", "vital", "vivien",
    "walter", "william", "xavier", "yves", "yvon", "zacharie", "zephirin",
})

_FEMALE_PRENOMS = frozenset({
    "adelaide", "adele", "adeline", "adolphine", "adrienne", "agathe", "aglae",
    "agnes", "aimee", "albertine", "alexandrine", "alice", "aline",
    "alix", "alodie", "alphonsine", "amandine", "amelie", "anais", "anastasie",
    "andree", "angele", "angeline", "angelique", "anna", "anne",
    "annette", "antoinette", "apolline", "appoline", "armande", "armandine",
    "arnouldine", "arthemise", "augusta", "augustine", "aurelie", "aurore",
    "barbe", "bathilde", "beatrice", "benedicte", "bernadette", "berthe",
    "blanche", "blandine", "brigitte",
    "caroline", "catherine", "cecile", "celeste", "celestine", "celina", "celine",
    "cesarine", "chantal", "charlotte", "chloe", "christiane", "christine",
    "claire", "clara", "clarisse", "claudine", "clemence", "clementine", "clotilde",
    "colette", "colombe", "constance", "coralie", "corinne",
    "danielle", "delphine", "denise", "desiree", "diane", "dominique", "dorothee",
    "edith", "edmee", "edwige", "eleonore", "eliane", "elisa", "elisabeth",
    "elise", "elodie", "eloise", "elsie", "elvire", "emilienne", "emilie",
    "emma", "emmanuelle", "emerence", "ernestine", "estelle", "esther",
    "etiennette", "eugenie", "eulalie", "euphemie", "euphrosine", "eva", "eve",
    "fabienne", "fanny", "felicie", "felicite", "fernande", "flavie", "flora",
    "flore", "florence", "florentine", "france", "francine", "francoise",
    "frederique", "frida",
    "gabrielle", "genevieve", "georgette", "germaine", "germanie", "gertrude",
    "ghislaine", "gilberte", "ginette", "gisele", "guillemette",
    "helene", "heloise", "henriette", "hermance", "hermine", "honorine",
    "hortense", "huguette", "hyacinthe",
    "ida", "irene", "irma", "isabelle", "isadora",
    "jacqueline", "jane", "janine", "jeanne", "jeannette", "jeannine",
    "jenny", "joelle", "josephe", "josephine", "josette", "josseline",
    "judith", "julia", "julie", "julienne", "juliette", "justine",
    "laetitia", "laure", "laurence", "laurentine", "lea", "leocadie", "leone",
    "leonie", "leontine", "lidia", "liliane", "line", "lise", "lisette",
    "louisa", "louise", "louisette", "lucie", "lucienne", "lucile", "lucrece", "lydie",
    "madeleine", "magali", "manon", "marcelle", "marcelline", "marguerite",
    "maria", "marianne", "marie", "marie-louise", "marielle", "mariette",
    "marion", "marthe", "martine", "mary", "mathilde", "maud", "mauricette",
    "melanie", "michele", "micheline", "mireille", "modeste", "monique", "myriam",
    "nadine", "nathalie", "nicole", "nina", "noelle", "noemi", "noemie",
    "octavie", "odette", "odile", "olga", "olympe", "ophelie",
    "palmyre", "pascale", "paule", "paulette", "pauline", "pelagie", "perrine",
    "philiberte", "philippine", "philomene", "pierrette", "prudente",
    "rachel", "raymonde", "regina", "regine", "reine", "renee",
    "robertine", "rolande", "rosa", "rosalie", "rose", "roseline", "rosine",
    "sabine", "salome", "sarah", "scholastique", "seraphine", "severine",
    "sidonie", "simone", "simonne", "solange", "sophie", "stephanie", "suzanne", "sylvie",
    "tatiana", "therese", "ursule",
    "valentine", "valerie", "veronique", "victoire", "victoria", "victorine",
    "virginie", "viviane", "yvette", "yvonne", "zoe",
})


class _Node:
    """Minimal HTML DOM node avoiding external BeautifulSoup dependency."""

    __slots__ = ("name", "attrs", "children", "parent", "decomposed")

    def __init__(self, name: str, attrs: Optional[Dict[str, Optional[str]]] = None, parent: Optional["_Node"] = None):
        self.name = name
        self.attrs: Dict[str, Optional[str]] = dict(attrs or {})
        self.children: List["_Node | str"] = []
        self.parent = parent
        self.decomposed = False

    def append(self, child: "_Node | str") -> None:
        if isinstance(child, _Node):
            child.parent = self
        self.children.append(child)

    def clear(self) -> None:
        for ch in self.children:
            if isinstance(ch, _Node):
                ch.parent = None
        self.children.clear()

    def extract(self) -> "_Node":
        if self.parent is not None and self in self.parent.children:
            self.parent.children.remove(self)
        self.parent = None
        return self

    def decompose(self) -> None:
        self.extract()
        self.clear()
        self.decomposed = True

    def get(self, key: str, default: Any = None) -> Any:
        val = self.attrs.get(key)
        return default if val is None else val

    def find_all(self, names: str | Tuple[str, ...] | List[str], *, recursive: bool = True) -> List["_Node"]:
        target = {names} if isinstance(names, str) else set(names)
        out: List[_Node] = []
        for ch in self.children:
            if isinstance(ch, _Node):
                if ch.name in target:
                    out.append(ch)
                if recursive:
                    out.extend(ch.find_all(target, recursive=True))
        return out

    def find(self, names: str | Tuple[str, ...] | List[str], *, recursive: bool = True) -> Optional["_Node"]:
        found = self.find_all(names, recursive=recursive)
        return found[0] if found else None

    def get_text(self, sep: str = "", strip: bool = False) -> str:
        parts: List[str] = []

        def _walk(node: "_Node | str") -> None:
            if isinstance(node, str):
                s = node.strip() if strip else node
                if s:
                    parts.append(s)
                elif not strip and node:
                    parts.append(node)
                return
            for ch in node.children:
                _walk(ch)

        _walk(self)
        text = sep.join(parts) if sep else "".join(parts)
        return text.strip() if strip else text

    def to_html(self) -> str:
        if self.name == "#root":
            return "".join(ch if isinstance(ch, str) else ch.to_html() for ch in self.children)
        attr_parts: List[str] = []
        for k, v in self.attrs.items():
            if v is None:
                attr_parts.append(f" {k}")
            else:
                attr_parts.append(f' {k}="{escape(str(v), quote=True)}"')
        attr_s = "".join(attr_parts)
        if self.name in _VOID_TAGS and not self.children:
            return f"<{self.name}{attr_s}>"
        inner = "".join(escape(ch, quote=False) if isinstance(ch, str) else ch.to_html() for ch in self.children)
        return f"<{self.name}{attr_s}>{inner}</{self.name}>"


class _DOMBuilder(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = _Node("#root")
        self.cur = self.root

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        node = _Node(t, {k.lower(): v for k, v in attrs}, parent=self.cur)
        self.cur.append(node)
        if t not in _VOID_TAGS:
            self.cur = node

    def handle_startendtag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        node = _Node(t, {k.lower(): v for k, v in attrs}, parent=self.cur)
        self.cur.append(node)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        node = self.cur
        while node is not None and node.name != "#root":
            if node.name == t:
                self.cur = node.parent or self.root
                return
            node = node.parent

    def handle_data(self, data: str) -> None:
        if data:
            self.cur.append(data)


def _parse_dom(html_str: str) -> _Node:
    parser = _DOMBuilder()
    parser.feed(html_str)
    parser.close()
    return parser.root


def _strip_accents(s: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")


def _parse_age_years(age_text: str) -> Optional[float]:
    s = age_text.lower().strip()
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*(ans?|a\b|mois|m\b|jours?|j\b|semaine)", s)
    if m:
        val = float(m.group(1).replace(",", "."))
        unit = m.group(2)
        if unit.startswith("m") or unit.startswith("j") or unit.startswith("semaine"):
            return val / 12.0 if unit.startswith("m") else val / 365.0
        return val
    m2 = re.search(r"\b(\d{1,3})\b", s)
    if m2:
        val = float(m2.group(1))
        if 0 <= val <= 115:
            return val
    return None


def _analyze_row_constraints(
    nom_text: str,
    prof_text: str,
    obs_text: str,
    age_text: str,
) -> Tuple[Optional[str], Optional[int], List[int]]:
    age = _parse_age_years(age_text)
    rel_text = f" {prof_text} {obs_text} ".lower()
    nom_l = f" {nom_text} ".lower()
    rel_no_job = re.sub(r"\bfemme\s+de\s+(chambre|m[eé]nage|confiance|charge)\b", "", rel_text)

    is_femme_cue = bool(re.search(
        r"\b(femme du pr[eé]c[eé]dent|femme du precedent|sa femme|son [eé]pouse|[eé]pouse|epouse|ép\.|ep\.|f\.e)\b",
        rel_no_job + " " + nom_l,
    ))
    is_fille_cue = bool(re.search(r"\b(fille|soeur|sœur|bru|servante|femme de chambre|couturi[eè]re|ling[eè]re|cuisini[eè]re)\b", rel_text))
    is_fils_cue = bool(re.search(r"\b(fils|gar[cç]on|valet|domestique male)\b", rel_text))
    is_veuve_cue = bool(re.search(r"\b(veuve|v\.e|vve)\b", rel_text + " " + nom_l))
    is_veuf_cue = bool(re.search(r"\b(veuf)\b", rel_text))

    if is_veuve_cue:
        return "F", 5, [5]
    if is_veuf_cue:
        return "M", 2, [2]
    if is_femme_cue:
        return "F", 4, [4]
    if is_fille_cue and not is_fils_cue:
        return ("F", None, [3, 4]) if (age is not None and age >= 40) else ("F", 3, [3])
    if is_fils_cue:
        return ("M", None, [0, 1]) if (age is not None and age >= 40) else ("M", 0, [0])

    if age is not None:
        if age < 18.0:
            return None, None, [0, 3]
        if age < 40.0:
            return None, None, [0, 1, 3, 4]
        return None, None, [1, 2, 4, 5]
    return None, None, [0, 1, 2, 3, 4, 5]


def _check_section_grid(sec: Optional[_Node]) -> Tuple[bool, int, Dict[str, Any]]:
    if sec is None:
        return True, 0, {"widths": [], "overlaps": [], "overflow_cols": [], "empty_tr": False}
    trs = sec.find_all("tr", recursive=False)
    if not trs:
        return True, 0, {"widths": [], "overlaps": [], "overflow_cols": [], "empty_tr": False}
    active_rs: Dict[int, int] = {}
    widths: List[int] = []
    overlaps: List[Tuple[int, int]] = []
    empty_tr = False
    for r_i, tr in enumerate(trs):
        cells = tr.find_all(["th", "td"], recursive=False)
        if not cells:
            empty_tr = True
        col = 0
        next_rs: Dict[int, int] = {}
        for cell in cells:
            while col in active_rs:
                if active_rs[col] > 1:
                    next_rs[col] = active_rs[col] - 1
                col += 1
            cs = max(1, int(cell.get("colspan", 1)))
            rs = max(1, int(cell.get("rowspan", 1)))
            for cc in range(col, col + cs):
                if cc in next_rs:
                    overlaps.append((r_i, cc))
                if rs > 1:
                    next_rs[cc] = rs - 1
            col += cs
        while col in active_rs:
            if active_rs[col] > 1:
                next_rs[col] = active_rs[col] - 1
            col += 1
        widths.append(col)
        active_rs = next_rs
    overflow = [c for c, rem in active_rs.items() if rem > 0]
    ok = (not empty_tr) and (len(set(widths)) <= 1) and (not overlaps) and (not overflow)
    return ok, (widths[0] if widths else 0), {
        "widths": sorted(set(widths)),
        "overlaps": overlaps[:5],
        "overflow_cols": overflow,
        "empty_tr": empty_tr,
    }


def _expand_section_grid(sec: Optional[_Node]) -> Tuple[int, List[Dict[int, _Node]]]:
    if sec is None:
        return 0, []
    trs = sec.find_all("tr", recursive=False)
    grid: List[Dict[int, _Node]] = []
    active_rs: Dict[int, Tuple[int, _Node]] = {}
    max_cols = 0
    for tr in trs:
        row_map: Dict[int, _Node] = {}
        next_rs: Dict[int, Tuple[int, _Node]] = {}
        col = 0
        for cell in tr.find_all(["th", "td"], recursive=False):
            while col in active_rs:
                rem, prev_cell = active_rs[col]
                row_map[col] = prev_cell
                if rem > 1:
                    next_rs[col] = (rem - 1, prev_cell)
                col += 1
            cs = max(1, int(cell.get("colspan", 1)))
            rs = max(1, int(cell.get("rowspan", 1)))
            for cc in range(col, col + cs):
                row_map[cc] = cell
                if rs > 1:
                    next_rs[cc] = (rs - 1, cell)
            col += cs
        while col in active_rs:
            rem, prev_cell = active_rs[col]
            row_map[col] = prev_cell
            if rem > 1:
                next_rs[col] = (rem - 1, prev_cell)
            col += 1
        max_cols = max(max_cols, col)
        grid.append(row_map)
        active_rs = next_rs
    return max_cols, grid


def _parse_coord(coord_str: Optional[str]) -> Optional[Tuple[float, float, float, float, float]]:
    if not coord_str:
        return None
    m = _COORD_RE.match(str(coord_str))
    if not m:
        return None
    return tuple(float(m.group(i)) for i in range(1, 6))  # type: ignore[return-value]


def _cell_coord(cell: _Node) -> Optional[Tuple[float, float, float, float, float]]:
    best: Optional[Tuple[float, float, float, float, float]] = None
    for sp in cell.find_all("span"):
        c = _parse_coord(sp.get("coord"))
        if c is None:
            continue
        if best is None:
            best = c
        else:
            best = (min(best[0], c[0]), min(best[1], c[1]), max(best[2], c[2]), max(best[3], c[3]), best[4])
    return best


def _majority_page_angle(root: _Node) -> float:
    samples: List[Tuple[float, int]] = []
    for sp in root.find_all("span"):
        c = _parse_coord(sp.get("coord"))
        if c is None:
            continue
        a = c[4]
        if -15.0 <= a <= 15.0:
            w = max(1, len(sp.get_text(strip=True)))
            samples.append((a, w))
    if not samples:
        return 0.0
    samples.sort(key=lambda x: x[0])
    total_w = sum(w for _, w in samples)
    cum = 0
    for a, w in samples:
        cum += w
        if cum >= total_w * 0.5:
            return float(a)
    return float(samples[len(samples) // 2][0])


def _deskew_xy(x: float, y: float, angle_deg: float) -> Tuple[float, float]:
    if abs(angle_deg) < 0.25:
        return x, y
    rad = math.radians(-angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    dx, dy = x - 500.0, y - 500.0
    return 500.0 + dx * ca - dy * sa, 500.0 + dx * sa + dy * ca


def _guess_sex_strict(firstname: str) -> str:
    fn = _strip_accents(firstname.lower()).strip()
    seen: set[str] = set()
    for tok in re.split(r"[\s\-.,]+", fn):
        if not tok:
            continue
        in_f = tok in _FEMALE_PRENOMS
        in_m = tok in _MALE_PRENOMS
        if in_f and not in_m:
            seen.add("F")
        elif in_m and not in_f:
            seen.add("M")
    return next(iter(seen)) if len(seen) == 1 else "?"


def _to_grayscale(image_source: Any) -> Optional[np.ndarray]:
    if image_source is None:
        return None
    if isinstance(image_source, (str, Path)):
        return cv2.imread(str(image_source), cv2.IMREAD_GRAYSCALE)
    if isinstance(image_source, Image.Image):
        return np.asarray(image_source.convert("L"))
    if isinstance(image_source, np.ndarray):
        if image_source.ndim == 2:
            return image_source
        return cv2.cvtColor(image_source, cv2.COLOR_RGB2GRAY)
    return None


def _detect_vertical_rulings(
    image_source: Any,
    angle_deg: float = 0.0,
    y_lo: float = 0.14,
    y_hi: float = 0.88,
) -> List[Tuple[float, float]]:
    img = _to_grayscale(image_source)
    if img is None or img.size == 0:
        return []
    H, W = img.shape[:2]
    if 0.4 <= abs(angle_deg) <= 12.0:
        mat = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), -angle_deg, 1.0)
        img = cv2.warpAffine(img, mat, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    inv = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 12)
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(24, H // 32)))
    vlines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, vk)

    n_bands = 3
    ys = np.linspace(y_lo, y_hi, n_bands + 1)
    band_peaks: List[List[float]] = []
    min_d = max(5, int(0.009 * W))
    for b in range(n_bands):
        r0, r1 = int(ys[b] * H), int(ys[b + 1] * H)
        if r1 <= r0:
            band_peaks.append([])
            continue
        proj = vlines[r0:r1, :].mean(axis=0) / 255.0
        peaks: List[int] = []
        for x in range(W):
            if proj[x] > 0.22:
                if not peaks or x - peaks[-1] > min_d:
                    peaks.append(x)
                elif proj[x] > proj[peaks[-1]]:
                    peaks[-1] = x
        band_peaks.append([px * 1000.0 / W for px in peaks])

    if not band_peaks[1]:
        return []
    y_centers = [0.5 * (ys[b] + ys[b + 1]) * 1000.0 for b in range(n_bands)]
    tracked: List[Tuple[float, float]] = []
    for x_mid in band_peaks[1]:
        pts_y = [y_centers[1]]
        pts_x = [x_mid]
        for b in (0, 2):
            cands = [xc for xc in band_peaks[b] if abs(xc - x_mid) <= 18.0]
            if cands:
                best_x = min(cands, key=lambda xc: abs(xc - x_mid))
                pts_y.append(y_centers[b])
                pts_x.append(best_x)
        if len(pts_x) >= 2:
            slope = float(np.polyfit(pts_y, pts_x, 1)[0])
            x_at_500 = float(np.mean(pts_x) + slope * (500.0 - float(np.mean(pts_y))))
            tracked.append((x_at_500, slope))
    tracked.sort(key=lambda t: t[0])
    merged: List[Tuple[float, float]] = []
    for x500, sl in tracked:
        if not merged or abs(x500 - merged[-1][0]) > 10.0:
            merged.append((x500, sl))
    return merged


def _dedup_tr_coord_duplicates(tr: _Node) -> bool:
    cells = tr.find_all(["td", "th"], recursive=False)
    if len(cells) <= 1:
        return False
    seen: List[Tuple[str, Tuple[float, float, float, float]]] = []
    removed = False
    for cell in cells:
        txt = cell.get_text(" ", strip=True)
        c = _cell_coord(cell)
        if not txt or c is None:
            continue
        x1, y1, x2, y2, _ = c
        dup = False
        for p_txt, (px1, py1, px2, py2) in seen:
            ix1, iy1 = max(x1, px1), max(y1, py1)
            ix2, iy2 = min(x2, px2), min(y2, py2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            area = max(1e-3, (x2 - x1) * (y2 - y1))
            parea = max(1e-3, (px2 - px1) * (py2 - py1))
            iou = inter / max(1e-3, area + parea - inter)
            if iou >= 0.70 and txt == p_txt:
                dup = True
                break
        if dup:
            cell.decompose()
            removed = True
        else:
            seen.append((txt, (x1, y1, x2, y2)))
    return removed


def _infer_target_width_and_bounds(
    tbl: _Node,
    angle_deg: float,
    rulings: List[Tuple[float, float]],
) -> Tuple[Optional[int], Optional[List[Tuple[float, float, float]]]]:
    thead = tbl.find("thead")
    tbody = tbl.find("tbody")
    if tbody is None:
        return None, None

    tb_trs = tbody.find_all("tr", recursive=False)
    tb_widths: List[int] = []
    tb_eff_widths: List[int] = []
    _, tb_grid = _expand_section_grid(tbody)
    for tr, rm in zip(tb_trs, tb_grid):
        cells = tr.find_all(["td", "th"], recursive=False)
        if len(cells) == 1 and int(cells[0].get("colspan", 1)) > 2:
            continue
        w = sum(max(1, int(c.get("colspan", 1))) for c in cells)
        if w >= 2:
            tb_widths.append(w)
        eff_w = (max(rm.keys()) + 1) if rm else 0
        if eff_w >= 2:
            tb_eff_widths.append(eff_w)

    th_last_cells: List[_Node] = []
    th_w = 0
    if thead is not None:
        th_ok, th_grid_w, _ = _check_section_grid(thead)
        th_trs = thead.find_all("tr", recursive=False)
        if th_trs:
            th_last_cells = th_trs[-1].find_all(["td", "th"], recursive=False)
        if th_ok and th_grid_w >= 2:
            th_w = th_grid_w
        else:
            # Estimate header width from the numbering row or widest expanded row when grid has shifts
            _, th_grid = _expand_section_grid(thead)
            th_eff = [max(rm.keys()) + 1 for rm in th_grid if rm]
            for tr in reversed(th_trs):
                cs = tr.find_all(["td", "th"], recursive=False)
                if len(cs) >= 4 and all(re.match(r"^\d+\.?$", c.get_text(strip=True)) for c in cs):
                    th_w = len(cs)
                    break
            if th_w < 2 and th_last_cells:
                th_w = sum(max(1, int(c.get("colspan", 1))) for c in th_last_cells)
            if th_w < 2 and th_eff:
                th_w = max(set(th_eff), key=th_eff.count)

    max_plausible_w = max([th_w] + tb_widths + [24])
    if len(rulings) >= 4:
        max_plausible_w = max(max_plausible_w, len(rulings))
    # Only count expanded tbody widths that are not inflated by overlapping rowspan collisions
    plausible_eff = [ew for ew, rw in zip(tb_eff_widths, tb_widths) if ew <= max(rw + 6, th_w + 2, max_plausible_w)]
    eff_pool = plausible_eff or tb_widths
    mode_tb_w = max(set(eff_pool), key=eff_pool.count) if eff_pool else 0
    if th_w >= 4 and len(rulings) >= 4:
        body_xs = []
        for tr in tb_trs[:20]:
            for c in tr.find_all(["td", "th"], recursive=False):
                cc = _cell_coord(c)
                if cc is not None:
                    cx, _ = _deskew_xy(0.5 * (cc[0] + cc[2]), 0.5 * (cc[1] + cc[3]), angle_deg)
                    body_xs.append(cx)
        if body_xs:
            min_bx, max_bx = min(body_xs) - 25.0, max(body_xs) + 25.0
            in_rul = [r for r in rulings if min_bx <= r[0] <= max_bx]
            if len(in_rul) >= 4:
                n_img_cols = len(in_rul) - 1
                if th_w == n_img_cols and (len(set(eff_pool)) > 1 or abs(n_img_cols - mode_tb_w) <= 3):
                    cols = [(in_rul[i][0], in_rul[i + 1][0], 0.5 * (in_rul[i][1] + in_rul[i + 1][1])) for i in range(n_img_cols)]
                    return n_img_cols, cols

    if mode_tb_w >= 2 and len(set(eff_pool)) == 1 and th_w in (0, mode_tb_w):
        W = mode_tb_w
    else:
        if th_w >= 2 and (len(set(eff_pool)) > 1 or abs(th_w - mode_tb_w) <= 3):
            W = th_w
        else:
            W = mode_tb_w
        if W < 2:
            return None, None

    centers: List[List[float]] = [[] for _ in range(W)]
    if len(th_last_cells) == W and all(int(c.get("colspan", 1)) == 1 for c in th_last_cells):
        for k, c in enumerate(th_last_cells):
            cc = _cell_coord(c)
            if cc is not None:
                cx, _ = _deskew_xy(0.5 * (cc[0] + cc[2]), 0.5 * (cc[1] + cc[3]), angle_deg)
                centers[k].append(cx)

    for tr in tb_trs:
        cells = tr.find_all(["td", "th"], recursive=False)
        if len(cells) != W or any(int(c.get("colspan", 1)) != 1 or int(c.get("rowspan", 1)) != 1 for c in cells):
            continue
        for k, c in enumerate(cells):
            cc = _cell_coord(c)
            if cc is not None:
                cx, _ = _deskew_xy(0.5 * (cc[0] + cc[2]), 0.5 * (cc[1] + cc[3]), angle_deg)
                centers[k].append(cx)

    # Backfill missing column centers from expanded tbody rows of exact logical width W
    if any(not xs for xs in centers):
        for rm in tb_grid:
            eff_w = (max(rm.keys()) + 1) if rm else 0
            if eff_w != W:
                continue
            for k in range(W):
                if k in rm and int(rm[k].get("colspan", 1)) == 1:
                    cc = _cell_coord(rm[k])
                    if cc is not None:
                        cx, _ = _deskew_xy(0.5 * (cc[0] + cc[2]), 0.5 * (cc[1] + cc[3]), angle_deg)
                        centers[k].append(cx)

    col_med_filled: List[Optional[float]] = [float(np.median(xs)) if xs else None for xs in centers]
    if any(m is None for m in col_med_filled):
        if len(th_last_cells) == W and all(int(c.get("colspan", 1)) == 1 for c in th_last_cells):
            for k, c in enumerate(th_last_cells):
                if col_med_filled[k] is None:
                    cc = _cell_coord(c)
                    if cc is not None:
                        cx, _ = _deskew_xy(0.5 * (cc[0] + cc[2]), 0.5 * (cc[1] + cc[3]), angle_deg)
                        col_med_filled[k] = cx

    if any(m is None for m in col_med_filled):
        all_known = [m for m in col_med_filled if m is not None]
        if all_known and len(rulings) >= W + 1:
            lo_x, hi_x = min(all_known) - 45.0, max(all_known) + 45.0
            in_rul = [r for r in rulings if lo_x <= r[0] <= hi_x]
            if len(in_rul) == W + 1:
                cols = [(in_rul[i][0], in_rul[i + 1][0], 0.5 * (in_rul[i][1] + in_rul[i + 1][1])) for i in range(W)]
                return W, cols
        return W, None

    meds = [m for m in col_med_filled if m is not None]
    if not all(meds[i] < meds[i + 1] for i in range(len(meds) - 1)):
        return W, None

    slopes = [float(np.median([r[1] for r in rulings]))] * W if len(rulings) >= 4 else [0.0] * W
    edges = [max(0.0, meds[0] - 0.5 * (meds[1] - meds[0]))]
    for i in range(W - 1):
        mid = 0.5 * (meds[i] + meds[i + 1])
        near = [r for r in rulings if meds[i] + 2.0 < r[0] < meds[i + 1] - 2.0]
        if near:
            edges.append(min(near, key=lambda r: abs(r[0] - mid))[0])
        else:
            edges.append(mid)
    edges.append(min(1000.0, meds[-1] + 0.5 * (meds[-1] - meds[-2])))

    bounds = [(edges[i], edges[i + 1], slopes[i]) for i in range(W)]
    return W, bounds


def _col_at_xy(x: float, y: float, bounds: List[Tuple[float, float, float]]) -> int:
    best_k = 0
    best_dist = float("inf")
    for k, (x0, x1, slope) in enumerate(bounds):
        shift = slope * (y - 500.0)
        lo, hi = x0 + shift, x1 + shift
        if lo <= x <= hi:
            return k
        d = abs(x - 0.5 * (lo + hi))
        if d < best_dist:
            best_dist = d
            best_k = k
    return best_k


def _reproject_row_to_width(
    tr: _Node,
    W: int,
    bounds: Optional[List[Tuple[float, float, float]]],
    angle_deg: float,
    active_rs: Dict[int, int],
    *,
    is_tfoot: bool = False,
    is_thead: bool = False,
) -> Tuple[bool, Dict[int, int]]:
    cells = tr.find_all(["td", "th"], recursive=False)
    free_cols = [c for c in range(W) if c not in active_rs]
    next_rs = {c: rem - 1 for c, rem in active_rs.items() if rem > 1}

    if len(cells) == 1 and int(cells[0].get("colspan", 1)) > 1:
        cells[0].attrs["colspan"] = str(len(free_cols)) if len(free_cols) > 1 else "1"
        if int(cells[0].get("colspan", 1)) == 1:
            cells[0].attrs.pop("colspan", None)
        rs = max(1, int(cells[0].get("rowspan", 1)))
        if rs > 1:
            for c in free_cols:
                next_rs[c] = rs - 1
        return True, next_rs

    raw_w = sum(max(1, int(c.get("colspan", 1))) for c in cells)
    if bounds is not None and len(free_cols) >= 1:
        non_empty = [c for c in cells if c.get_text(" ", strip=True) or int(c.get("rowspan", 1)) > 1 or int(c.get("colspan", 1)) > 1]
        if is_tfoot and cells and int(cells[0].get("colspan", 1)) > 1 and len(non_empty) >= 2:
            label_cell = cells[0]
            rest = [c for c in cells[1:] if c.get_text(" ", strip=True)]
            placed: Dict[int, _Node] = {}
            first_k: Optional[int] = None
            for c in rest:
                cc = _cell_coord(c)
                if cc is None:
                    continue
                cx, cy = _deskew_xy(0.5 * (cc[0] + cc[2]), 0.5 * (cc[1] + cc[3]), angle_deg)
                k = _col_at_xy(cx, cy, bounds)
                while k in placed and k + 1 < W:
                    k += 1
                if k < W and k not in placed:
                    placed[k] = c
                    first_k = k if first_k is None else min(first_k, k)
            if placed and first_k is not None and first_k >= 1:
                if first_k > 1:
                    label_cell.attrs["colspan"] = str(first_k)
                else:
                    label_cell.attrs.pop("colspan", None)
                new_cells: List[_Node] = [label_cell]
                for k in range(first_k, W):
                    if k in placed:
                        cell = placed[k]
                        cell.attrs.pop("colspan", None)
                        new_cells.append(cell)
                    else:
                        new_cells.append(_Node("td"))
                for old in cells:
                    if old is not label_cell and old not in placed.values():
                        old.decompose()
                tr.clear()
                for nc in new_cells:
                    tr.append(nc)
                return True, next_rs

        if all(int(c.get("colspan", 1)) == 1 for c in non_empty):
            targets: List[Tuple[int, _Node]] = []
            can_project = True
            for c in non_empty:
                cc = _cell_coord(c)
                if cc is None:
                    can_project = False
                    break
                cx, cy = _deskew_xy(0.5 * (cc[0] + cc[2]), 0.5 * (cc[1] + cc[3]), angle_deg)
                k_raw = _col_at_xy(cx, cy, bounds)
                if is_thead and free_cols and k_raw not in free_cols:
                    k_raw = min(free_cols, key=lambda fc: abs(fc - k_raw))
                targets.append((k_raw, c))

            if can_project and targets:
                merged_targets: List[Tuple[int, _Node]] = []
                for idx_t, (k_want, c) in enumerate(targets):
                    should_merge = False
                    if (
                        merged_targets
                        and merged_targets[-1][0] == k_want
                        and (is_thead or (int(c.get("rowspan", 1)) == 1 and int(merged_targets[-1][1].get("rowspan", 1)) == 1))
                        and c.get_text(strip=True) not in _CHECK_MARKS
                        and merged_targets[-1][1].get_text(strip=True) not in _CHECK_MARKS
                    ):
                        prev_cc = _cell_coord(merged_targets[-1][1])
                        cur_cc = _cell_coord(c)
                        if is_thead:
                            same_col_excess = len(targets) > len(free_cols) or raw_w > len(free_cols)
                            if same_col_excess:
                                should_merge = True
                        else:
                            vert_stacked = (
                                prev_cc is not None
                                and cur_cc is not None
                                and abs(0.5 * (prev_cc[0] + prev_cc[2]) - 0.5 * (cur_cc[0] + cur_cc[2])) <= 12.0
                                and 0.5 * (cur_cc[1] + cur_cc[3]) > 0.5 * (prev_cc[1] + prev_cc[3]) + 2.0
                            )
                            if vert_stacked and (
                                len(targets) > len(free_cols)
                                or raw_w > len(free_cols)
                                or (idx_t + 1 < len(targets) and targets[idx_t + 1][0] <= k_want + 1)
                            ):
                                should_merge = True
                    if should_merge:
                        dst = merged_targets[-1][1]
                        for ch in list(c.children):
                            dst.append(" ")
                            dst.append(ch)
                        c.decompose()
                    else:
                        merged_targets.append((k_want, c))
                if is_thead and len(merged_targets) > len(free_cols) and len(free_cols) >= 1:
                    while len(merged_targets) > len(free_cols) and len(merged_targets) >= 2:
                        best_m = None
                        best_dx = float("inf")
                        for mi in range(len(merged_targets) - 1):
                            c1, c2 = _cell_coord(merged_targets[mi][1]), _cell_coord(merged_targets[mi + 1][1])
                            if c1 is None or c2 is None:
                                continue
                            dx = abs(0.5 * (c2[0] + c2[2]) - 0.5 * (c1[0] + c1[2]))
                            if dx < best_dx:
                                best_dx = dx
                                best_m = mi
                        if best_m is None:
                            break
                        k_keep, dst = merged_targets[best_m]
                        _, src = merged_targets.pop(best_m + 1)
                        for ch in list(src.children):
                            dst.append(" ")
                            dst.append(ch)
                        src.decompose()
                targets = merged_targets

                slot_map: Dict[int, _Node] = {}
                prev_pos = -1
                ok_place = True
                for k_want, c in targets:
                    avail = [idx for idx, _ in enumerate(free_cols) if idx > prev_pos]
                    if not avail:
                        ok_place = False
                        break
                    best_idx = min(avail, key=lambda idx: (abs(free_cols[idx] - k_want), idx))
                    if abs(free_cols[best_idx] - k_want) > 2 and raw_w == len(free_cols):
                        ok_place = False
                        break
                    slot_map[free_cols[best_idx]] = c
                    prev_pos = best_idx

                if ok_place:
                    orig_cols = []
                    pos = 0
                    t_set = {c for _, c in targets}
                    for c in cells:
                        if c.decomposed:
                            continue
                        if pos < len(free_cols):
                            if c in t_set:
                                orig_cols.append((free_cols[pos], c))
                            pos += max(1, int(c.get("colspan", 1)))
                    moved = any(col != k for k, c in slot_map.items() for col, oc in orig_cols if oc is c)
                    if raw_w != len(free_cols) or moved or len(targets) != len(non_empty):
                        tag_name = next((c.name for c in cells if not c.decomposed), "td")
                        new_row_cells: List[_Node] = []
                        for col in free_cols:
                            if col in slot_map:
                                nc = slot_map[col]
                                rs = max(1, int(nc.get("rowspan", 1)))
                                if rs > 1:
                                    next_rs[col] = rs - 1
                                new_row_cells.append(nc)
                            else:
                                new_row_cells.append(_Node(tag_name))
                        for c in cells:
                            if not c.decomposed and c not in slot_map.values():
                                c.decompose()
                        tr.clear()
                        for nc in new_row_cells:
                            tr.append(nc)
                        return True, next_rs

    cells = tr.find_all(["td", "th"], recursive=False)
    raw_w = sum(max(1, int(c.get("colspan", 1))) for c in cells)
    if raw_w > len(free_cols):
        to_drop = raw_w - len(free_cols)
        for c in reversed(cells):
            if to_drop <= 0:
                break
            if not c.get_text(" ", strip=True) and int(c.get("colspan", 1)) == 1 and int(c.get("rowspan", 1)) == 1:
                c.decompose()
                to_drop -= 1
    elif raw_w < len(free_cols):
        tag_name = cells[-1].name if cells else "td"
        for _ in range(len(free_cols) - raw_w):
            tr.append(_Node(tag_name))

    cells_after = tr.find_all(["td", "th"], recursive=False)
    pos = 0
    for c in cells_after:
        cs = max(1, int(c.get("colspan", 1)))
        rs = max(1, int(c.get("rowspan", 1)))
        for off in range(cs):
            if pos + off < len(free_cols) and rs > 1:
                next_rs[free_cols[pos + off]] = rs - 1
        pos += cs
    return raw_w != len(free_cols), next_rs


def _is_canonical_thead_level(tr: _Node) -> bool:
    cells = tr.find_all(["th", "td"], recursive=False)
    if not cells:
        return False
    texts = [_strip_accents(c.get_text(" ", strip=True).lower()) for c in cells]
    if len(cells) >= 4 and all(re.match(r"^\d+\.?$", t) for t in texts if t) and sum(1 for t in texts if t) >= 4:
        return True
    joined = " ".join(texts)
    if any(k in joined for k in ("sexe masculin", "sexe feminin", "garcon", "hommes marie", "femmes mariee")):
        return True
    return False


def _merge_multiline_thead_overflow_rows(thead: _Node, W: int, angle_deg: float) -> bool:
    """Merge vertically split multi-line header continuation rows upward into parent <th> cells."""
    changed = False
    while True:
        trs = thead.find_all("tr", recursive=False)
        if len(trs) < 3 or _check_section_grid(thead)[0]:
            break
        merged_any = False
        active_rs: Dict[int, _Node] = {}
        rem_rs: Dict[int, int] = {}
        for ri, tr in enumerate(trs):
            free_cols = [col for col in range(W) if col not in rem_rs]
            cells = tr.find_all(["th", "td"], recursive=False)
            non_empty = [c for c in cells if c.get_text(" ", strip=True)]
            if (
                ri >= 1
                and (ri < len(trs) - 1 or len(free_cols) == 0)
                and non_empty
                and not _is_canonical_thead_level(tr)
                and len(non_empty) > len(free_cols)
                and all(int(c.get("colspan", 1)) == 1 and int(c.get("rowspan", 1)) == 1 for c in cells)
            ):
                # Candidate parent cells from previous row / active rowspan cells whose X covers these fragments
                parents: List[Tuple[float, float, float, float, _Node]] = []
                seen_p: set[int] = set()
                for c_prev in trs[ri - 1].find_all(["th", "td"], recursive=False) + list(active_rs.values()):
                    if id(c_prev) in seen_p or int(c_prev.get("colspan", 1)) > 1:
                        continue
                    seen_p.add(id(c_prev))
                    cc = _cell_coord(c_prev)
                    if cc is not None:
                        x0, _ = _deskew_xy(cc[0], cc[1], angle_deg)
                        x1, _ = _deskew_xy(cc[2], cc[3], angle_deg)
                        if x1 < x0:
                            x0, x1 = x1, x0
                        parents.append((0.5 * (x0 + x1), x0, x1, 0.5 * (cc[1] + cc[3]), c_prev))

                matches: List[Tuple[_Node, _Node]] = []
                ok_match = bool(parents)
                for c in non_empty:
                    cc = _cell_coord(c)
                    if cc is None:
                        ok_match = False
                        break
                    cx, _ = _deskew_xy(0.5 * (cc[0] + cc[2]), 0.5 * (cc[1] + cc[3]), angle_deg)
                    min_dx = min(abs(p[0] - cx) for p in parents)
                    # Break equal/near-equal X ties toward the lowest parent line so reading order stays top-to-bottom
                    best_p = min(
                        [p for p in parents if abs(p[0] - cx) <= min_dx + 6.0],
                        key=lambda p: (-p[3], abs(p[0] - cx)),
                    )
                    tol = max(28.0, 0.75 * (best_p[2] - best_p[1]))
                    if abs(best_p[0] - cx) > tol:
                        ok_match = False
                        break
                    matches.append((c, best_p[4]))

                if ok_match and matches:
                    for c_src, c_dst in matches:
                        if c_dst.children:
                            c_dst.append(" ")
                        for ch in list(c_src.children):
                            c_dst.append(ch)
                    for pj in range(ri):
                        for pc in trs[pj].find_all(["th", "td"], recursive=False):
                            prs = max(1, int(pc.get("rowspan", 1)))
                            if pj + prs > ri:
                                if prs - 1 <= 1:
                                    pc.attrs.pop("rowspan", None)
                                else:
                                    pc.attrs["rowspan"] = str(prs - 1)
                    tr.decompose()
                    changed = True
                    merged_any = True
                    break

            next_rem = {col: r - 1 for col, r in rem_rs.items() if r > 1}
            next_act = {col: node for col, node in active_rs.items() if col in next_rem}
            pos = 0
            for c in cells:
                cs = max(1, int(c.get("colspan", 1)))
                rs = max(1, int(c.get("rowspan", 1)))
                for off in range(cs):
                    if pos + off < len(free_cols) and rs > 1:
                        col_id = free_cols[pos + off]
                        next_rem[col_id] = rs - 1
                        next_act[col_id] = c
                pos += cs
            rem_rs = next_rem
            active_rs = next_act
        if not merged_any:
            break
    return changed


def _repair_thead_structure(thead: _Node, W: int, bounds: Optional[List[Tuple[float, float, float]]], angle_deg: float) -> bool:
    changed = False
    trs = thead.find_all("tr", recursive=False)
    for tr in trs:
        if _dedup_tr_coord_duplicates(tr):
            changed = True

    if len(trs) >= 3:
        r0_cells = trs[0].find_all(["th", "td"], recursive=False)
        sexe_cells = [
            c for c in r0_cells
            if any(k in _strip_accents(c.get_text(" ", strip=True).lower()) for k in ("sexe masculin", "sexe feminin"))
        ]
        has_etat = any("etat civil" in _strip_accents(c.get_text(" ", strip=True).lower()) for c in r0_cells)
        if has_etat and len(sexe_cells) == 2 and trs[1].find_all(["th", "td"], recursive=False):
            r1_cells = trs[1].find_all(["th", "td"], recursive=False)
            if not any("sexe" in _strip_accents(c.get_text(" ", strip=True).lower()) for c in r1_cells):
                for sc in sexe_cells:
                    sc.extract()
                    sc.attrs["colspan"] = "3"
                    sc.attrs.pop("rowspan", None)
                    trs[1].append(sc)
                changed = True

    if _merge_multiline_thead_overflow_rows(thead, W, angle_deg):
        changed = True
        trs = thead.find_all("tr", recursive=False)

    ok, w_now, _ = _check_section_grid(thead)
    if not ok or w_now != W:
        for ri, tr in enumerate(trs):
            rem_rows = len(trs) - ri
            for c in tr.find_all(["th", "td"], recursive=False):
                rs = max(1, int(c.get("rowspan", 1)))
                if rs > rem_rows:
                    if rem_rows <= 1:
                        c.attrs.pop("rowspan", None)
                    else:
                        c.attrs["rowspan"] = str(rem_rows)
                    changed = True

        trs = thead.find_all("tr", recursive=False)
        if len(trs) >= 3 and not _check_section_grid(thead)[0]:
            for ri in range(len(trs) - 1, 0, -1):
                cs = trs[ri].find_all(["th", "td"], recursive=False)
                if len(cs) <= 2 and sum(max(1, int(c.get("colspan", 1))) for c in cs) <= 2 and ri < len(trs) - 1:
                    prev_rs: Dict[int, int] = {}
                    for pj in range(ri):
                        pfree = [col for col in range(W) if col not in prev_rs]
                        pnxt = {col: rem - 1 for col, rem in prev_rs.items() if rem > 1}
                        pos = 0
                        for pc in trs[pj].find_all(["th", "td"], recursive=False):
                            pcs = max(1, int(pc.get("colspan", 1)))
                            prs = max(1, int(pc.get("rowspan", 1)))
                            for off in range(pcs):
                                if pos + off < len(pfree) and prs > 1:
                                    pnxt[pfree[pos + off]] = prs - 1
                            pos += pcs
                        prev_rs = pnxt
                    if len(prev_rs) == W:
                        for pj in range(ri):
                            for pc in trs[pj].find_all(["th", "td"], recursive=False):
                                prs = max(1, int(pc.get("rowspan", 1)))
                                if pj + prs > ri:
                                    if prs - 1 <= 1:
                                        pc.attrs.pop("rowspan", None)
                                    else:
                                        pc.attrs["rowspan"] = str(prs - 1)
                        trs[ri].decompose()
                        changed = True
                        trs = thead.find_all("tr", recursive=False)
                        break

        active_rs: Dict[int, int] = {}
        for ri, tr in enumerate(trs):
            free_cols = [col for col in range(W) if col not in active_rs]
            cells = tr.find_all(["th", "td"], recursive=False)
            cur_w = sum(max(1, int(c.get("colspan", 1))) for c in cells)
            if cur_w > len(free_cols) and bounds is not None and free_cols and all(int(c.get("colspan", 1)) == 1 for c in cells):
                c_row, active_rs = _reproject_row_to_width(tr, W, bounds, angle_deg, active_rs, is_thead=True)
                changed = changed or c_row
                continue
            if cur_w > len(free_cols):
                for c in reversed(cells):
                    if cur_w <= len(free_cols):
                        break
                    if not c.get_text(" ", strip=True) and int(c.get("colspan", 1)) == 1:
                        c.decompose()
                        cur_w -= 1
                        changed = True
                cells = tr.find_all(["th", "td"], recursive=False)
                cur_w = sum(max(1, int(c.get("colspan", 1))) for c in cells)
                if cur_w > len(free_cols):
                    for c in reversed(cells):
                        cs = max(1, int(c.get("colspan", 1)))
                        if cs > 1 and cur_w > len(free_cols):
                            cut = min(cs - 1, cur_w - len(free_cols))
                            if cs - cut <= 1:
                                c.attrs.pop("colspan", None)
                            else:
                                c.attrs["colspan"] = str(cs - cut)
                            cur_w -= cut
                            changed = True
            elif cur_w < len(free_cols):
                if ri == len(trs) - 1 and bounds is not None:
                    c_row, active_rs = _reproject_row_to_width(tr, W, bounds, angle_deg, active_rs, is_thead=True)
                    changed = changed or c_row
                    continue
                if len(free_cols) - cur_w <= 6:
                    for _ in range(len(free_cols) - cur_w):
                        tr.append(_Node("th"))
                        changed = True

            next_rs = {c: rem - 1 for c, rem in active_rs.items() if rem > 1}
            pos = 0
            for c in tr.find_all(["th", "td"], recursive=False):
                cs = max(1, int(c.get("colspan", 1)))
                rs = max(1, int(c.get("rowspan", 1)))
                for off in range(cs):
                    if pos + off < len(free_cols) and rs > 1:
                        next_rs[free_cols[pos + off]] = rs - 1
                pos += cs
            active_rs = next_rs
    return changed


def _move_cell_contents(src: _Node, dst: _Node) -> None:
    children = list(src.children)
    src.clear()
    dst.clear()
    for ch in children:
        dst.append(ch)


def _apply_census_semantics(tbl: _Node) -> bool:
    thead = tbl.find("thead")
    tbody = tbl.find("tbody")
    if thead is None or tbody is None:
        return False
    _, th_grid = _expand_section_grid(thead)
    col_all: Dict[int, List[str]] = {}
    for rm in th_grid:
        for c, cell in rm.items():
            col_all.setdefault(c, []).append(cell.get_text(" ", strip=True))

    civil_cols: List[int] = []
    nom_c = pre_c = age_c = qual_c = obs_c = None
    for c in sorted(col_all):
        joined = _strip_accents(" ".join(col_all[c]).lower())
        if any(k in joined for k in ("garcon", "homme", "veufs", "filles", "femme", "veuves")):
            civil_cols.append(c)
        elif re.search(r"\bnom\b|\bnoms\b", joined) and "prenom" not in joined and nom_c is None:
            nom_c = c
        elif "prenom" in joined and pre_c is None:
            pre_c = c
        elif re.search(r"\bage\b|\bannee\b", joined) and age_c is None:
            age_c = c
        elif any(k in joined for k in ("titres", "situation", "profession")) and qual_c is None:
            qual_c = c
        elif "observ" in joined and obs_c is None:
            obs_c = c

    if len(civil_cols) != 6 or nom_c is None:
        return False
    if pre_c is None and (nom_c + 1) in col_all and not "".join(col_all[nom_c + 1]).strip():
        pre_c = nom_c + 1

    _, tb_grid = _expand_section_grid(tbody)
    changed = False
    for rm in tb_grid:
        if nom_c not in rm or not any(cc in rm for cc in civil_cols):
            continue
        if any(int(rm[cc].get("colspan", 1)) > 1 for cc in (nom_c, pre_c, age_c) if cc is not None and cc in rm):
            continue
        if obs_c is None and age_c is not None and (age_c + 1) in rm:
            obs_c = age_c + 1

        if age_c is not None and obs_c is not None and age_c in rm and obs_c in rm:
            age_txt = rm[age_c].get_text(" ", strip=True)
            obs_txt = rm[obs_c].get_text(" ", strip=True)
            if age_txt and _WIFE_REL_RE.search(age_txt) and _parse_age_years(age_txt) is None:
                if not obs_txt and rm[age_c] is not rm[obs_c]:
                    _move_cell_contents(rm[age_c], rm[obs_c])
                    changed = True

        if age_c is not None and age_c in rm:
            age_txt = rm[age_c].get_text(" ", strip=True)
            for cc in civil_cols:
                if cc not in rm:
                    continue
                ct = rm[cc].get_text(" ", strip=True)
                if ct and _AGE_UNIT_RE.match(ct):
                    if not age_txt and rm[cc] is not rm[age_c]:
                        _move_cell_contents(rm[cc], rm[age_c])
                        age_txt = rm[age_c].get_text(" ", strip=True)
                        changed = True
                    else:
                        rm[cc].clear()
                        changed = True

        checked_k = [k for k, cc in enumerate(civil_cols) if cc in rm and rm[cc].get_text(" ", strip=True) in _CHECK_MARKS]
        if checked_k:
            for cc in civil_cols:
                if cc in rm and rm[cc].get_text(" ", strip=True) in _NOISE_CIVIL:
                    rm[cc].clear()
                    changed = True

        nom_t = rm[nom_c].get_text(" ", strip=True) if nom_c in rm else ""
        pre_t = rm[pre_c].get_text(" ", strip=True) if (pre_c is not None and pre_c in rm) else ""
        qual_t = rm[qual_c].get_text(" ", strip=True) if (qual_c is not None and qual_c in rm) else ""
        age_t = rm[age_c].get_text(" ", strip=True) if (age_c is not None and age_c in rm) else ""
        obs_t = rm[obs_c].get_text(" ", strip=True) if (obs_c is not None and obs_c in rm) else ""
        age_y = _parse_age_years(age_t)

        _, forced_idx, allowed = _analyze_row_constraints(nom_t, qual_t, obs_t, age_t)
        sex_g = _guess_sex_strict(pre_t)

        if len(checked_k) > 1:
            if forced_idx is not None and forced_idx in checked_k:
                keep_k = forced_idx
            else:
                pool = list(checked_k)
                if sex_g == "M":
                    m_pool = [k for k in pool if k in (0, 1, 2)]
                    if m_pool:
                        pool = m_pool
                elif sex_g == "F":
                    f_pool = [k for k in pool if k in (3, 4, 5)]
                    if f_pool:
                        pool = f_pool
                if allowed:
                    a_pool = [k for k in pool if k in allowed]
                    if a_pool:
                        pool = a_pool
                keep_k = pool[0]
            for k in checked_k:
                if k != keep_k and civil_cols[k] in rm:
                    rm[civil_cols[k]].clear()
            checked_k = [keep_k]
            changed = True

        if len(checked_k) == 1:
            ck = checked_k[0]
            target_k: Optional[int] = None
            ql = _strip_accents(qual_t.lower() + " " + obs_t.lower())
            if _WIFE_REL_RE.search(ql) or any(w in ql for w in ("femme du pr", "sa femme", "son epouse")):
                if ck != 4:
                    target_k = 4
            elif re.search(r"\b(veuve|v\.?e|vve)\b", _strip_accents(f"{nom_t} {pre_t} {qual_t}".lower())) and sex_g != "M":
                if ck != 5:
                    target_k = 5
            elif age_y is not None and age_y < 14.0 and ck in (1, 2, 4, 5):
                target_k = 3 if (sex_g == "F" or (sex_g != "M" and ck in (4, 5))) else 0
            elif sex_g == "F" and ck in (0, 1, 2):
                target_k = 3 if (age_y is not None and age_y < 14.0) else ck + 3
            elif sex_g == "M" and ck in (3, 4, 5):
                target_k = 0 if (age_y is not None and age_y < 14.0) else ck - 3

            if (
                target_k is not None
                and target_k != ck
                and civil_cols[ck] in rm
                and civil_cols[target_k] in rm
                and not rm[civil_cols[target_k]].get_text(" ", strip=True)
            ):
                _move_cell_contents(rm[civil_cols[ck]], rm[civil_cols[target_k]])
                changed = True
    return changed


def collapse_rowspan_continuations_in_table(tbl: _Node) -> bool:
    """Compile `<td rowspan="0"></td>` continuation markers in `<tbody>`/`<tfoot>` back to `rowspan="N"`."""
    changed = False
    for sec_name in ("tbody", "tfoot"):
        sec = tbl.find(sec_name, recursive=False)
        if sec is None:
            continue
        trs = sec.find_all("tr", recursive=False)
        if not trs:
            continue
        active_rs: Dict[int, int] = {}
        col_owner: Dict[int, Tuple[_Node, int]] = {}
        for tr in trs:
            next_rs = {c: rem - 1 for c, rem in active_rs.items() if rem > 1}
            col = 0
            for cell in list(tr.find_all(["td", "th"], recursive=False)):
                while col in active_rs:
                    col += 1
                try:
                    cs = max(1, int(cell.get("colspan", 1)))
                except (ValueError, TypeError):
                    cs = 1
                raw_rs = cell.get("rowspan")
                is_cont = (
                    str(raw_rs).strip() == "0"
                    and not cell.get_text(strip=True)
                    and cell.find("span") is None
                )
                if is_cont:
                    owner_info = col_owner.get(col)
                    if owner_info is not None and owner_info[1] == cs:
                        owner = owner_info[0]
                        try:
                            cur_rs = max(1, int(owner.get("rowspan", 1)))
                        except (ValueError, TypeError):
                            cur_rs = 1
                        owner.attrs["rowspan"] = str(cur_rs + 1)
                        cell.decompose()
                        changed = True
                        col += cs
                        continue
                    cell.attrs.pop("rowspan", None)
                    changed = True
                    orig_rs = 1
                else:
                    try:
                        orig_rs = max(1, int(raw_rs if raw_rs is not None else 1))
                    except (ValueError, TypeError):
                        orig_rs = 1

                for dc in range(cs):
                    col_owner[col + dc] = (cell, cs)
                    if orig_rs > 1:
                        next_rs[col + dc] = orig_rs - 1
                col += cs
            active_rs = next_rs
    return changed


def collapse_rowspan_continuations(raw_html: str) -> str:
    """Compile Option 2 `<td rowspan="0"></td>` markers back into standard `rowspan="N"`."""
    if not raw_html or "<table" not in raw_html or ('rowspan="0"' not in raw_html and "rowspan='0'" not in raw_html):
        return raw_html
    prefix_fence = ""
    suffix_fence = ""
    body = raw_html
    m_open = _OPEN_FENCE_RE.match(body)
    if m_open:
        prefix_fence = m_open.group(1)
        body = body[m_open.end():]
    m_close = _CLOSE_FENCE_RE.search(body)
    if m_close:
        suffix_fence = m_close.group(1)
        body = body[:m_close.start()]

    root = _parse_dom(body)
    changed = False
    for tbl in root.find_all("table"):
        if collapse_rowspan_continuations_in_table(tbl):
            changed = True
    if not changed:
        return raw_html
    return f"{prefix_fence}{root.to_html()}{suffix_fence}"


def postcorrect_html_fragment(
    raw_html: str,
    *,
    crop_image: Any = None,
    apply_semantics: bool = True,
    merge_ase_orphan_rows: bool = True,
) -> Tuple[str, Dict[str, Any]]:
    """Apply deterministic table post-correction to an HTML fragment (preserving outer ```html fences)."""
    if "<table" not in raw_html:
        return raw_html, {"changed": False, "tables": 0}

    prefix_fence = ""
    suffix_fence = ""
    body = raw_html
    m_open = _OPEN_FENCE_RE.match(body)
    if m_open:
        prefix_fence = m_open.group(1)
        body = body[m_open.end():]
    m_close = _CLOSE_FENCE_RE.search(body)
    if m_close:
        suffix_fence = m_close.group(1)
        body = body[:m_close.start()]

    root = _parse_dom(body)
    tables = root.find_all("table")
    if not tables:
        return raw_html, {"changed": False, "tables": 0}

    angle_deg = _majority_page_angle(root)
    rulings = _detect_vertical_rulings(crop_image, angle_deg=angle_deg) if crop_image is not None else []

    changed = False
    stats: Dict[str, Any] = {
        "angle_deg": round(angle_deg, 2),
        "n_rulings": len(rulings),
        "tables": len(tables),
        "grid_repaired": 0,
        "semantics_repaired": 0,
        "ase_rows_merged": 0,
    }

    for tbl in tables:
        if collapse_rowspan_continuations_in_table(tbl):
            changed = True
        for tr in tbl.find_all("tr"):
            if _dedup_tr_coord_duplicates(tr):
                changed = True

        if merge_ase_orphan_rows:
            tb = tbl.find("tbody")
            if tb is not None:
                trs = tb.find_all("tr", recursive=False)
                if len(trs) > 10:
                    for ri in range(len(trs) - 1, 0, -1):
                        cur = trs[ri]
                        c_cells = cur.find_all(["td", "th"], recursive=False)
                        non_e = [(idx, c.get_text(" ", strip=True)) for idx, c in enumerate(c_cells) if c.get_text(" ", strip=True)]
                        if len(non_e) == 1 and non_e[0][0] >= 10 and not re.search(r"\d", non_e[0][1]) and len(non_e[0][1]) <= 25:
                            prev_cells = trs[ri - 1].find_all(["td", "th"], recursive=False)
                            col_i = non_e[0][0]
                            if col_i < len(prev_cells) and prev_cells[col_i].get_text(" ", strip=True):
                                sp_prev = prev_cells[col_i].find("span")
                                sp_cur = c_cells[col_i].find("span")
                                if sp_prev and sp_cur:
                                    prev_text = prev_cells[col_i].get_text(" ", strip=True)
                                    cur_text = c_cells[col_i].get_text(" ", strip=True)
                                    sp_prev.clear()
                                    sp_prev.append(f"{prev_text} {cur_text}".strip())
                                cur.decompose()
                                changed = True
                                stats["ase_rows_merged"] += 1
                                trs = tb.find_all("tr", recursive=False)
                                if len(trs) <= 10:
                                    break

        W, bounds = _infer_target_width_and_bounds(tbl, angle_deg, rulings)
        if W is not None:
            thead = tbl.find("thead")
            if thead is not None and _repair_thead_structure(thead, W, bounds, angle_deg):
                changed = True
                stats["grid_repaired"] += 1

            for sec_name in ("tbody", "tfoot"):
                sec = tbl.find(sec_name)
                if sec is None:
                    continue
                trs_sec = sec.find_all("tr", recursive=False)
                for ri, tr in enumerate(trs_sec):
                    rem_rows = len(trs_sec) - ri
                    for c in tr.find_all(["td", "th"], recursive=False):
                        rs = max(1, int(c.get("rowspan", 1)))
                        if rs > rem_rows:
                            if rem_rows <= 1:
                                c.attrs.pop("rowspan", None)
                            else:
                                c.attrs["rowspan"] = str(rem_rows)
                            changed = True

                ok_sec, w_sec, _ = _check_section_grid(sec)
                if sec_name == "tbody" and bounds is not None and len(bounds) == W:
                    active_span_tags: Dict[int, Tuple[int, _Node]] = {}
                    for ri, tr in enumerate(trs_sec):
                        active_span_tags = {
                            c: (s_ri, tag)
                            for c, (s_ri, tag) in active_span_tags.items()
                            if s_ri + max(1, int(tag.get("rowspan", 1))) > ri
                        }
                        for c in tr.find_all(["td", "th"], recursive=False):
                            if not c.get_text(" ", strip=True):
                                continue
                            cc = _cell_coord(c)
                            if cc is None:
                                continue
                            cx, cy = _deskew_xy(0.5 * (cc[0] + cc[2]), 0.5 * (cc[1] + cc[3]), angle_deg)
                            k_want = _col_at_xy(cx, cy, bounds)
                            if k_want in active_span_tags:
                                s_ri, span_tag = active_span_tags[k_want]
                                new_rs = ri - s_ri
                                if new_rs <= 1:
                                    span_tag.attrs.pop("rowspan", None)
                                else:
                                    span_tag.attrs["rowspan"] = str(new_rs)
                                del active_span_tags[k_want]
                                changed = True
                        for c in tr.find_all(["td", "th"], recursive=False):
                            rs = max(1, int(c.get("rowspan", 1)))
                            if rs > 1:
                                cc = _cell_coord(c)
                                if cc is not None:
                                    cx, cy = _deskew_xy(0.5 * (cc[0] + cc[2]), 0.5 * (cc[1] + cc[3]), angle_deg)
                                    k_span = _col_at_xy(cx, cy, bounds)
                                    if k_span not in active_span_tags:
                                        active_span_tags[k_span] = (ri, c)
                    ok_sec, w_sec, _ = _check_section_grid(sec)

                if not ok_sec or w_sec != W:
                    active_rs: Dict[int, int] = {}
                    for tr in trs_sec:
                        row_ch, active_rs = _reproject_row_to_width(
                            tr, W, bounds, angle_deg, active_rs, is_tfoot=(sec_name == "tfoot")
                        )
                        if row_ch:
                            changed = True
                    stats["grid_repaired"] += 1

        if apply_semantics:
            th = tbl.find("thead")
            tb = tbl.find("tbody")
            th_ok, th_w, _ = _check_section_grid(th)
            tb_ok, tb_w, _ = _check_section_grid(tb)
            if th_ok and tb_ok and th_w > 0 and th_w == tb_w:
                if _apply_census_semantics(tbl):
                    changed = True
                    stats["semantics_repaired"] += 1

    stats["changed"] = changed
    if not changed:
        return raw_html, stats
    return f"{prefix_fence}{root.to_html()}{suffix_fence}", stats
