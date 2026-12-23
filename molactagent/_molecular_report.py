"""Render recorded decisions, chemical structures, and evidence in standalone HTML."""

from __future__ import annotations

import re
import json
from base64 import b64encode
from collections import Counter
from functools import lru_cache
from html import escape
from math import isfinite
from urllib.parse import urlsplit

from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

from ._molecular_depiction import prepared_depiction
from ._molecular_report_assets import NAVIGATION, STYLE
from ._molecules import CLASSES
from .pp.descriptors import compute

_VIEW_NAMES = {
    "panel": "Reference panel",
    "pairwise": "Pairwise reference comparisons",
    "review": "Independent review",
    "halogen_deletion": "Halogen comparison",
    "stereo_gate_pair": "Stereochemistry and terminal-group comparison",
    "stereo_pair": "Paired stereochemistry comparisons",
}
_EVIDENCE_HEADINGS = {
    "test_position": "How the test compound fits",
    "class_contrast": "How the references differ",
    "halogen_change_interpretation": "Halogen comparison",
    "terminal_class_match": "Comparison of terminal groups",
    "scaffold_type": "Scaffold and flexibility",
    "smallest_structural_difference": "Smallest structural difference",
    "why_this_pair_is_relevant": "Why these references are relevant",
    "rationale": "Chemical rationale",
    "counter_evidence": "Counter-evidence and limitations",
}
_PROPERTIES = {
    "NumHDonors": ("Hydrogen-bond donors", 0),
    "NumHAcceptors": ("Hydrogen-bond acceptors", 0),
    "MolLogP": ("Calculated logP", 2),
    "TPSA": ("Polar surface area (Å²)", 1),
    "MolWt": ("Molecular weight (Da)", 1),
    "NumRotatableBonds": ("Rotatable bonds", 0),
    "RingCount": ("Rings", 0),
}
_ARYL_HALOGENS = {
    "F": "Aryl fluorine atoms", "Cl": "Aryl chlorine atoms",
    "Br": "Aryl bromine atoms", "I": "Aryl iodine atoms",
}
_PAIR_VIEWS = {"pairwise", "stereo_pair"}
_FOCUSED_COMPARISONS = {
    "halogen_deletion": "The model examined whether the change in halogen substitution could affect activity.",
    "stereo_gate_pair": "The model compared stereochemistry and terminal groups with measured compounds.",
    "stereo_pair": "The model compared pairs of measured compounds to assess the effect of stereochemistry.",
}
_CALL_STATES = {
    "accepted": "Accepted judgment",
    "uncertain": "Model abstained",
    "truncated": "Truncated response",
    "invalid_response": "Invalid response",
    "authentication_error": "Authentication or permission error",
    "request_error": "API request failed",
    "timeout": "Request timed out",
}
_HIGHLIGHT = (0.98, 0.76, 0.38)
_REFERENCE_MENTION = re.compile(
    r"\b(?:ref(?:erence)?s\s*[#=]?\s*(?P<group>\d+\b(?:(?:\s*,\s*(?:and\s+)?|\s+and\s+)\d+\b)*)"
    r"|ref(?:erence)?\s*[#=]?\s*(?P<single>\d+)\b)", re.I,
)


def _text(value):
    return escape(str(value)) if value is not None else "—"


def _view_name(view):
    return _VIEW_NAMES.get(view, "Additional comparison")


@lru_cache(maxsize=256)
def _terminal_sites(smiles):
    """Index unambiguous terminal single-bond sites by their marked structure."""
    mol = Chem.MolFromSmiles(smiles)
    sites = {}
    if mol is None:
        return sites
    for atom in mol.GetAtoms():
        if atom.GetDegree() != 1 or atom.GetAtomicNum() <= 1 or atom.GetAtomMapNum():
            continue
        bond = atom.GetBonds()[0]
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.GetBondDir() != Chem.BondDir.NONE:
            continue
        index = atom.GetIdx()
        neighbor = bond.GetOtherAtom(atom)
        marked = Chem.RWMol(mol)
        marked.ReplaceAtom(index, Chem.Atom(0))
        signature = Chem.MolToSmiles(marked, isomericSmiles=True)
        site = (neighbor.GetIdx(), index, neighbor.GetSymbol() + "–" + atom.GetSymbol())
        sites[signature] = None if signature in sites else site
    return sites


def _matched_ends(query, reference):
    query_sites, reference_sites = _terminal_sites(query), _terminal_sites(reference)
    pairs = [(left, reference_sites[key]) for key, left in query_sites.items()
             if left and reference_sites.get(key) and left[2] != reference_sites[key][2]]
    return pairs[0] if len(pairs) == 1 else None


@lru_cache(maxsize=256)
def _structure(smiles, site=None):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, {}, ""
    properties = compute(mol)
    properties.update(Counter(
        atom.GetSymbol() for atom in mol.GetAtoms()
        if atom.GetSymbol() in _ARYL_HALOGENS
        and any(neighbor.GetIsAromatic() and neighbor.GetAtomicNum() == 6 for neighbor in atom.GetNeighbors())
    ))
    notes = [f"Marked bond · {site[2]}"] if site else []

    try:
        depiction, crossings = prepared_depiction(mol)
        if depiction is None:
            return None, properties, ""
        if crossings:
            notes.append("Some bonds cross in this 2D projection. See the SMILES for connectivity.")
        drawer = rdMolDraw2D.MolDraw2DCairo(340, 176)
        drawer.drawOptions().prepareMolsBeforeDrawing = False
        drawer.drawOptions().fixedBondLength = 40
        drawer.drawOptions().setHighlightColour(_HIGHLIGHT)
        drawer.drawOptions().updateAtomPalette({8: (0.66, 0.13, 0.14), 9: (0, 0.39, 0.28)})
        drawer.DrawMolecule(
            depiction,
            highlightAtoms=list(site[:2]) if site else [],
            highlightBonds=[mol.GetBondBetweenAtoms(*site[:2]).GetIdx()] if site else [],
        )
        drawer.FinishDrawing()
        return b64encode(drawer.GetDrawingText()).decode("ascii"), properties, " ".join(notes)
    except (AttributeError, RuntimeError, ValueError):
        return None, properties, ""


def _compound_name(identifier, name):
    return f"{_text(name)} <small>{_text(identifier)}</small>" if name and name != identifier else _text(identifier)


def _image(png, alternate, note="", *, lazy=True):
    if png is None:
        return '<span class="diagram-missing">Structure drawing unavailable. See the SMILES.</span>'
    loading = ' loading="lazy"' if lazy else ""
    caption = f'<span class="diagram-note">{_text(note)}</span>' if note else ""
    return (f'<img src="data:image/png;base64,{png}" width="340" height="176" '
            f'alt="{_text(alternate)}"{loading}>{caption}')


def _molecule(smiles, identifier, name, role, style, *, row=None, row_url="", site=None):
    png, _, feature = _structure(smiles, site)
    alt = f"2D structure of {name or identifier}"
    measured = _measurement(row) if row else ""
    ref = f'<span><a href="{_text(row_url)}">Reference record</a></span>' if row_url else ""
    return f"""<figure class="structure {_text(style)}">
  <figcaption><span class="role">{_text(role)}</span><strong>{_compound_name(identifier, name)}</strong></figcaption>
  {_image(png, alt, feature)}
  <div class="structure-meta">{measured}{ref}<details><summary>SMILES</summary><code>{_text(smiles)}</code></details></div>
</figure>"""


def _source_link(row):
    url = str(row.get("source_url") or "").strip()
    try:
        parts = urlsplit(url)
        if parts.scheme in {"https", "http"} and parts.hostname and not (parts.username or parts.password):
            return f'<a href="{_text(url)}" rel="noreferrer">Measurement source</a>'
    except ValueError:
        pass
    return ""


def _measurement(row):
    observed = []
    if row.get("measurement"):
        observed.append(_text(row["measurement"]))
    if row.get("pchembl") is not None:
        observed.append(f'pChEMBL {_text(row["pchembl"])}')
    if source := _source_link(row):
        observed.append(source)
    return "<span>" + " · ".join(observed) + "</span>" if observed else ""


def _reference_url(anchor, position):
    return f"#{anchor}-ref-{position}"


def _reference_table(anchor, rows, names, uses, *, diagrams=True):
    measured = any(_measurement(row) for row in rows)
    potency_header = '<th scope="col">Reference measurement</th>' if measured else ""
    body = []
    for row in rows:
        position = row["position"]
        name = names.get(position)
        repeats = row.get("measurements", [])
        repeated = ""
        if repeats:
            items = "".join(
                f'<li>{_text(rep["reference"])} · {_text(rep["label"])} {_measurement(rep)}</li>'
                for rep in repeats
            )
            repeated = f'<details><summary>{len(repeats)} measurements of this structure</summary><ul>{items}</ul></details>'
        potency = f'<td>{_measurement(row) or "—"}</td>' if measured else ""
        identity = f'<code>{_text(row["smiles"])}</code>'
        if diagrams:
            png, _, note = _structure(row["smiles"])
            identity = _image(png, f"2D structure of {name or row['reference']}", note) + identity
        views = " · ".join(uses.get(position, [])) or "Available reference"
        body.append(f"""<tr id="{_reference_url(anchor, position)[1:]}">
  <th scope="row">{_compound_name(row["reference"], name)}</th><td>{_text(row["label"].capitalize())}</td>
  <td class="table-structure">{identity}</td>
  <td>{row["similarity"]:.3f}</td>{potency}<td>{_text(views)}{repeated}</td>
</tr>""")
    return f"""<div class="table-scroll" role="region" aria-label="Reference compounds" tabindex="0">
<table><thead><tr><th scope="col">Compound</th><th scope="col">Input label</th>
<th scope="col">Structure</th><th scope="col">Fingerprint similarity</th>{potency_header}
<th scope="col">Role in the record</th></tr></thead><tbody>{"".join(body)}</tbody></table></div>"""


def _property_table(result, name, references, names):
    compounds = [(name or result.identifier, result.smiles)]
    compounds.extend((names.get(row["position"]) or row["reference"], row["smiles"]) for row in references)
    columns = "".join(f'<th scope="col">{_text(identifier)}</th>' for identifier, _ in compounds)
    descriptors = [_structure(smiles)[1] for _, smiles in compounds]
    fields = dict(_PROPERTIES)
    for symbol, label in _ARYL_HALOGENS.items():
        if any(values.get(symbol, 0) for values in descriptors):
            fields[symbol] = (label, 0)
    rows = []
    for key, (label, digits) in fields.items():
        default = 0 if key in _ARYL_HALOGENS else float("nan")
        values = [properties.get(key, default) for properties in descriptors]
        cells = "".join(f"<td>{value:.{digits}f}</td>" if isfinite(value) else "<td>—</td>" for value in values)
        rows.append(f'<tr><th scope="row">{_text(label)}</th>{cells}</tr>')
    return f"""<details class="record">
  <summary>Properties and structural features calculated for this report</summary>
  <div class="table-scroll" role="region" aria-label="Calculated molecular properties" tabindex="0">
  <table><thead><tr><th scope="col">Property</th>{columns}</tr></thead><tbody>{"".join(rows)}</tbody></table>
</div></details>"""


def _evidence(vote, field):
    value = vote["evidence"].get(field) if vote else None
    return value.strip() if isinstance(value, str) else ""


def _evidence_groups(votes):
    """Keep model interpretations in request order, grouping exact evidence only."""
    groups = {}
    for vote in votes:
        if vote["parsed"]:
            positions = tuple(row["position"] for row in vote.get("references", []))
            key = (vote["view"], vote["label"], positions, json.dumps(vote["evidence"], sort_keys=True))
            groups.setdefault(key, []).append(vote)
    return list(groups.values())


def _citations(anchor, positions, rows, names, label):
    links = []
    for position in positions:
        if position in rows:
            identifier = rows[position]["reference"]
            name = names.get(position)
            text = f"{name} ({identifier})" if name and name != identifier else identifier
            links.append(f'<a href="{_reference_url(anchor, position)}">{_text(text)}</a>')
    return f'<p class="ref-links"><strong>{label}</strong> {" · ".join(links)}</p>' if links else ""


def _shown_rows(vote, panel):
    if vote and "references" in vote:
        return {row["position"]: row for row in vote["references"]}
    return panel


def _linked_text(anchor, vote, field, rows):
    value = _evidence(vote, field)
    fragments = []
    cursor = 0
    for match in _REFERENCE_MENTION.finditer(value):
        numbers = match.group("group") or match.group("single")
        parts = re.split(r"(\d+)", numbers)
        if not all(int(number) in rows for number in parts[1::2]):
            continue
        fragments.append(_text(value[cursor:match.start()]))
        for part in parts:
            if part.isdigit():
                position = int(part)
                identifier = rows[position]["reference"]
                fragments.append(f'<a href="{_reference_url(anchor, position)}">{_text(identifier)}</a>')
            else:
                fragments.append(_text(part))
        cursor = match.end()
    fragments.append(_text(value[cursor:]))
    return "".join(fragments)


def _class_badge(label):
    status = f"Predicted {label}" if label in CLASSES else "Inconclusive"
    style = label if label in CLASSES else "inconclusive"
    return f'<strong class="status {style}">{status}</strong>'


def _initial_label(result):
    return result.decision.get("initial_label") or result.decision.get("review", {}).get("initial_label")


def _decision_summary(result):
    decision = result.decision
    counts = decision.get("counts")
    method = decision.get("method")
    if not counts:
        return result.reason or "This compound has no recorded judgments."
    review = decision.get("review")
    if review:
        initial = review["initial_label"]
        opening = (f"The reference panel favored {initial}. A similarity check prompted an independent review. "
                   "The similarity and panel assessments had favored different classes. The model examined "
                   "the measured references again as a separate judgment. ")
        if review["status"] == "failed":
            return opening + "The review request failed to yield a usable reply. The panel decision stands."
        if review["status"] == "abstained":
            return opening + "The review found insufficient evidence for either class."
        return opening + f"The review supported {result.label} and supplied the final decision."
    if result.selected_view in _FOCUSED_COMPARISONS:
        initial = _initial_label(result)
        opening = f"The reference panel initially favored {initial}. " if initial in CLASSES else ""
        view = _view_name(result.selected_view).lower()
        return (opening + _FOCUSED_COMPARISONS[result.selected_view]
                + f" The {view} supplied the final call.")
    if method == "insufficient_votes":
        source = "pair comparisons" if result.selected_view == "pairwise" else "reference panel"
        text = (f"The {source} supplied {decision['decisive']} usable class judgments out of {decision['planned']}. "
                f"This run required {decision['required']}.")
        if any(call.get("status") == "authentication_error" for call in result.calls):
            text += " The AI service returned an authentication or permission error."
        elif result.calls and all(call.get("error") for call in result.calls):
            text += " The AI service failed to return a response. Check the API and response log."
        return text
    if method == "tie":
        if result.selected_view == "pairwise":
            return "The two classes received equal confidence-weighted support from the pair comparisons."
        if counts["active"] == counts["inactive"]:
            return "The two classes tied on both vote count and total model score."
        return "The total model scores tied under the panel's decision rule."
    if result.label not in CLASSES:
        return "The recorded judgments left the activity class unresolved."
    if result.selected_view == "pairwise":
        return "The pairwise reference comparisons supplied the final call through confidence-weighted voting."
    if method == "active_vote_threshold":
        minimum = decision.get("active_vote_minimum")
        return (f"The reference panel recorded {counts['active']} active votes. "
                f"This met the minimum of {minimum} active votes for assigning activity.")
    if method == "score_tiebreak":
        return "The panel vote counts tied. Their total model scores resolved the tie."
    return (f"{counts[result.label]} of {decision['planned']} planned reference-panel judgments "
            f"favored {result.label}.")

def _run_reading(result, *, demonstration=False):
    if demonstration:
        return "This decision comes from the saved replies for the demonstration."
    counts = result.decision.get("counts", {})
    if not counts:
        return result.reason or "No model judgment was recorded."
    review = result.decision.get("review", {})
    if review.get("status") == "abstained":
        return result.reason or "The independent review found insufficient evidence for either class."
    if review.get("status") == "failed":
        return f"The panel favored {result.label}. The independent review request did not yield a usable reply."
    if review.get("status") == "decided":
        return f"The independent review found that the measured comparisons favor {result.label}."
    if result.label in CLASSES:
        return f"The comparisons favor the {result.label} class in this assay."
    if result.decision.get("method") == "tie":
        if result.selected_view == "pairwise":
            return "The usable pair judgments had equal confidence-weighted class support."
        return "The usable judgments tied on class votes and total model scores."
    tags = {call.get("tag"): call.get("status") for call in result.calls}
    failures = Counter(tags.get(vote.get("call_tag")) or "request_error"
                       for vote in result.judgments
                       if vote["view"] == result.selected_view and not vote["parsed"])
    outcomes = [f'{counts["active"]} favored active', f'{counts["inactive"]} favored inactive',
                f'{counts["uncertain"]} abstained']
    failure_text = {"timeout": "timed out", "truncated": "reached the output limit",
                    "invalid_response": "failed evidence validation", "authentication_error": "failed authentication",
                    "request_error": "failed at the API"}
    outcomes.extend(f'{n} {failure_text.get(status, "failed")}' for status, n in failures.items())
    return (", ".join(outcomes) + f'. This run required {result.decision["required"]} usable class judgments.')


def _batch_row(anchor, result, name, *, demonstration=False):
    panel = {ref["position"]: ref for ref in (result.evidence_references or result.references)}
    rows = dict(panel)
    selected = [v for v in result.judgments if v["view"] == result.selected_view and v["parsed"]]
    for vote in selected:
        rows.update({ref["position"]: ref for ref in vote.get("references", [])})
    chosen = next((v for v in selected if v["label"] == result.label), None)
    if chosen is None and selected:
        chosen = next((v for v in selected if v["label"] == "Uncertain"), selected[0])
    cited = set(chosen["evidence"].get("reference_ids", [])) if chosen else set()
    links = []
    for label in CLASSES:
        options = [row for row in rows.values() if row["label"] == label and row["position"] in cited]
        if options:
            ref = max(options, key=lambda row: row["similarity"])
            links.append(f'<a href="{_reference_url(anchor, ref["position"])}">{_text(ref["reference"])}</a> ({label})')
    shown = _shown_rows(chosen, panel)
    evidence = _linked_text(anchor, chosen, "test_position", shown) or _linked_text(anchor, chosen, "rationale", shown)
    limitation = _linked_text(anchor, chosen, "counter_evidence", shown)
    independent = len({row["smiles"] for row in rows.values()})
    counts = result.decision.get("counts", {})
    state = (f'{counts.get("active", 0) + counts.get("inactive", 0)} class votes · '
             f'{counts.get("uncertain", 0)} abstained · {counts.get("failed", 0)} failed')
    review = result.decision.get("review")
    if review:
        state += " · " + {
            "decided": "independently reviewed",
            "abstained": "review inconclusive",
            "failed": "review response unusable",
        }[review["status"]]
    if not counts:
        state = _text(result.reason)
    return f"""<tr><th scope="row"><a href="#{anchor}">{_compound_name(result.identifier, name)}</a></th>
<td>{_class_badge(result.label)}<small>{state}</small></td>
<td><strong>{independent} distinct structures</strong><small>{" · ".join(links)}</small></td>
<td>{evidence or _text(_run_reading(result, demonstration=demonstration))}</td>
<td>{limitation or "No chemical limitation recorded."}</td></tr>"""


def _reference_records(result, notes):
    """Use the panel, recorded comparisons and citations to identify evidence."""
    rows = {row["position"]: row for row in result.evidence_references}
    uses = {}

    def register(position, view):
        roles = uses.setdefault(position, [])
        if view not in roles:
            roles.append(view)

    main = "Selected pair comparison" if result.selected_view == "pairwise" else "Reference panel"
    for row in result.references:
        position = row["position"]
        rows[position] = row
        register(position, main)
    for vote in result.judgments:
        view = _view_name(vote["view"])
        for row in vote.get("references", []):
            position = row["position"]
            rows[position] = row
            register(position, view)
        if vote["parsed"]:
            evidence = vote["evidence"]
            for position in evidence.get("reference_ids", []) + evidence.get("counter_reference_ids", []):
                if position in rows:
                    register(position, "Cited in a model judgment")

    for position, row in rows.items():
        annotation = notes.get(position, {})
        rows[position] = {
            **row,
            **{key: annotation[key] for key in ("measurement", "source_url") if annotation.get(key)},
        }
    return rows, uses


def _render_comparison(anchor, result, name, names, references, rows, uses, vote):
    marks = {}
    query_site = None
    for row in sorted(references, key=lambda row: row["similarity"], reverse=True):
        ends = _matched_ends(result.smiles, row["smiles"])
        if ends and (query_site is None or ends[0] == query_site):
            query_site, marks[row["position"]] = ends

    query_style = "query candidate-with-pair" if len(references) == 2 else "query"
    cards = [_molecule(result.smiles, result.identifier, name, "Candidate · activity to assess", query_style,
                       site=query_site)]
    for row in references:
        position = row["position"]
        role = row["label"].capitalize() + " reference"
        cards.append(_molecule(row["smiles"], row["reference"], names.get(position), role, row["label"], row=row,
                               row_url=_reference_url(anchor, position), site=marks.get(position)))
    local_change = ""
    if query_site:
        bonds = " and ".join(_text(mark[2]) for mark in marks.values())
        local_change = (f'<p class="bond-note"><strong>Marked substitution</strong> · '
                        f'{_text(query_site[2])} in the candidate and {bonds} in the comparison. '
                        'The matched structures differ at that site.</p>')
    metrics = []
    for row in references:
        position = row["position"]
        role = " · ".join(uses[position])
        metrics.append(f'<li>{_compound_name(row["reference"], names.get(position))} · '
                       f'Fingerprint similarity {row["similarity"]:.3f}<br><span class="scale-note">{_text(role)}</span></li>')
    interpretation = ""
    if vote:
        label = _judgment_status(vote)
        judgment_rows = _shown_rows(vote, rows)
        rationale = _linked_text(anchor, vote, "rationale", judgment_rows)
        counter = _linked_text(anchor, vote, "counter_evidence", judgment_rows)
        interpretation = (f'<p><strong>Recorded judgment</strong> · {label} · {_source(anchor, vote)}</p>'
                          f'<p class="judgment-summary">{rationale}</p>')
        if counter:
            interpretation += f'<p class="judgment-summary"><strong>Opposing evidence</strong> · {counter}</p>'
    columns = len(cards)
    return f"""<div class="structures" style="--columns:{columns}">{"".join(cards)}</div>
{local_change}
<ul class="evidence-counts">{"".join(metrics)}</ul>
{interpretation}
{_property_table(result, name, references, names)}"""


def _comparison_explorer(anchor, result, name, names, rows, uses, selected):
    pairs = []
    for vote in result.judgments:
        references = vote.get("references", [])
        if vote["view"] in _PAIR_VIEWS and len(references) == 2:
            pair = [rows[row["position"]] for row in references]
            labels = " / ".join(names.get(row["position"]) or row["reference"] for row in pair)
            title = f"{_view_name(vote['view'])} · {vote['repeat'] + 1} · {labels}"
            pairs.append((title, pair, vote))
    pairs.sort(key=lambda item: (
        item[2]["view"] != result.selected_view, not item[2]["parsed"], item[2]["label"] != result.label,
    ))

    preferred = [vote for vote in selected if vote["parsed"] and vote["label"] == result.label]
    cited = {position for vote in preferred or selected for position in vote["evidence"].get("reference_ids", [])}
    references = sorted(
        (rows[position] for position in uses),
        key=lambda row: (row["position"] not in cited, -row["similarity"]),
    )
    single = [(f'{names.get(row["position"]) or row["reference"]} · {row["label"].capitalize()}', [row], None)
              for row in references]
    if not (pairs or single):
        return ""
    groups = [("Measured references", single), ("Recorded pair comparisons", pairs)]
    if result.selected_view in _PAIR_VIEWS and pairs:
        groups.reverse()
    options = []
    views = []
    choices_id = f"{anchor}-comparisons"
    for group, items in groups:
        if not items:
            continue
        group_options = []
        for title, compared, vote in items:
            view_id = f"{choices_id}-{len(views) + 1}"
            hidden = " hidden" if views else ""
            content = _render_comparison(anchor, result, name, names, compared, rows, uses, vote)
            views.append(f'<div id="{view_id}"{hidden}>{content}</div>')
            group_options.append(f'<option value="{view_id}">{_text(title)}</option>')
        options.append(f'<optgroup label="{group}">{"".join(group_options)}</optgroup>')
    return f"""<section class="panel" id="{anchor}-comparison" aria-label="Comparison explorer">
  <div class="strip">Comparison explorer</div>
  <div class="control">
    <label for="{anchor}-which-comparison">Inspect a comparison</label>
    <select id="{anchor}-which-comparison" aria-controls="{choices_id}" data-comparison-select>
      {"".join(options)}
    </select>
  </div>
  <div id="{choices_id}">{"".join(views)}</div>
</section>"""


def _judgment_id(anchor, vote):
    return f"{anchor}-{vote['view']}-{vote['repeat'] + 1}"


def _source(anchor, vote):
    title = _view_name(vote["view"])
    return (f'<a href="#{_judgment_id(anchor, vote)}">'
            f'Read {_text(title.lower())} judgment {vote["repeat"] + 1}</a>')


def _interpretation(anchor, group, panel, names, title):
    vote = group[0]
    rows = _shown_rows(vote, panel)
    evidence = vote["evidence"]
    supports = _citations(anchor, evidence.get("reference_ids", []), rows, names, "Cited references")
    counter = _citations(anchor, evidence.get("counter_reference_ids", []), rows, names, "Cited for the limitation")
    same = f" · Identical evidence in {len(group)} judgments" if len(group) > 1 else ""
    reasoning = _linked_text(anchor, vote, "rationale", rows)
    caveat = _linked_text(anchor, vote, "counter_evidence", rows)
    if not reasoning:
        reasoning = "This response supplied no written rationale."
    opposing = (f'<aside class="counter"><h4>Opposing evidence and limitations</h4><p>{caveat}</p>{counter}</aside>'
                if caveat or counter else "")
    view = _view_name(vote["view"])
    layout = "interpretation" if opposing else "recorded-rationale"
    return f"""<section class="argument"><h3>{_text(title)}</h3>
<p class="scale-note">{_text(view)}</p><div class="{layout}">
  <div><p>{reasoning}</p>{supports}<p class="source">{_source(anchor, vote)}{same}</p></div>
  {opposing}
</div></section>"""

def _recorded_class(vote):
    if not vote["parsed"]:
        return "Unusable response"
    if vote["label"] == "Uncertain":
        return "Abstained"
    return vote["label"].capitalize()


def _judgment_status(vote):
    label = _text(_recorded_class(vote))
    return f'{label} · model score {vote["confidence"]:.3f}' if vote["parsed"] else label


def _judgment_table(anchor, judgments):
    body = []
    for vote in judgments:
        judgment = f'{_view_name(vote["view"])} · {vote["repeat"] + 1}'
        score = f'{vote["confidence"]:.3f}' if vote["parsed"] else "—"
        body.append(f"""<tr><th scope="row"><a href="#{_judgment_id(anchor, vote)}">{_text(judgment)}</a></th>
<td>{_text(_recorded_class(vote))}</td><td>{score}</td></tr>""")
    return f"""<h3>Recorded LLM judgments</h3>
<div class="table-scroll" role="region" aria-label="Recorded LLM judgments" tabindex="0">
<table><thead><tr><th scope="col">Comparison and judgment</th><th scope="col">Recorded class</th>
<th scope="col">Model score</th></tr></thead><tbody>{"".join(body)}</tbody></table>
</div><p class="scale-note">The model’s scores are uncalibrated. Follow a judgment to read its reasoning and citations.</p>"""


def _judgments(anchor, result, panel, names):
    if not (result.judgments or result.calls):
        return ""
    blocks = []
    call_ids = {call.get("tag"): f"{anchor}-request-{number}"
                for number, call in enumerate(result.calls, 1) if call.get("tag")}
    for vote in result.judgments:
        rows = _shown_rows(vote, panel)
        fields = "".join(
            f"<dt>{heading}</dt><dd>{_linked_text(anchor, vote, field, rows)}</dd>"
            for field, heading in _EVIDENCE_HEADINGS.items() if _evidence(vote, field)
        )
        if vote.get("error"):
            fields += f'<dt>Response error</dt><dd>{_text(vote["error"])}</dd>'
        evidence = vote["evidence"]
        citations = _citations(anchor, evidence.get("reference_ids", []), rows, names, "Cited references")
        citations += _citations(anchor, evidence.get("counter_reference_ids", []), rows, names, "Counter-evidence references")
        citations += _citations(anchor, [row["position"] for row in vote.get("references", [])], rows, names,
                                "References in this comparison")
        call = call_ids.get(vote.get("call_tag"))
        request = f'<p class="source"><a href="#{call}">View request outcome</a></p>' if call else ""
        blocks.append(f"""<details class="judgment">
  <summary>{_text(_view_name(vote["view"]))} · judgment {vote["repeat"] + 1} · {_judgment_status(vote)}</summary>
  <dl class="evidence" id="{_judgment_id(anchor, vote)}">{fields}</dl>{citations}{request}
</details>""")
    judgments = ""
    if blocks:
        judgments = f"""<details class="record">
  <summary>Individual LLM judgments ({len(blocks)})</summary>
  <p class="scale-note">Expand a judgment to inspect the model’s recorded chemical reasoning.</p>
  {"".join(blocks)}
</details>"""
    return f"""<section class="panel" id="{anchor}-judgments" aria-label="Judgment and request records">
  <div class="strip">Judgment and request records</div>
  {judgments}{_call_log(anchor, result.calls)}
</section>"""


def _call_log(anchor, calls):
    if not calls:
        return ""
    counts = Counter(call.get("status") for call in calls)
    summary = ", ".join(f"{count} {state.lower()}" for key, state in _CALL_STATES.items()
                        if (count := counts[key]))
    entries = []
    for number, call in enumerate(calls, 1):
        state = _CALL_STATES.get(call.get("status"), "Recorded response")
        code = call.get("detail") or call.get("error")
        details = f" · {_text(code)}" if code else ""
        attempts = call.get("http_attempts")
        attempted = f" · HTTP attempts {_text(attempts)}" if attempts is not None else ""
        retries = call.get("retry_failures", [])
        failed_attempts = ", ".join(
            f"HTTP {retry['status']}" if retry.get("status") else retry.get("type", "Request error")
            for retry in retries
        )
        if failed_attempts:
            attempted += f" · Request errors {_text(failed_attempts)}"
        backend = call.get("response_model")
        reported = f" · Reported model {_text(backend)}" if backend else ""
        entries.append(f'<li id="{anchor}-request-{number}"><strong>{state}</strong>{details}{attempted}{reported}</li>')
    return f"""<details class="record">
  <summary>API and response log ({len(calls)})</summary>
  <p>{_text(summary.capitalize())}</p><ol>{"".join(entries)}</ol>
</details>"""


def _overview(anchor, result, name, rows, uses, assay, single, observed, demonstration):
    selected = {row["position"] for row in result.references}
    decisive = sum(vote["parsed"] and vote["label"] in CLASSES for vote in result.judgments)
    stats = [
        (len(rows), "reference structures in the record"),
        (len(selected), "selected for pair comparisons" if result.selected_view == "pairwise"
         else "selected for the reference panel"),
        (decisive, "class judgments across all comparisons"),
    ]
    stats_html = "".join(
        f'<div class="stat"><strong>{number}</strong><span>{label}</span></div>'
        for number, label in stats
    )
    initial = _initial_label(result)
    score = ""
    if result.label in CLASSES:
        score = (f'<h3>Decision score</h3><span class="score">{result.confidence:.3f}</span>'
                 '<p class="scale-note">Recorded evidence score on a 0–1 scale. Uncalibrated.</p>')
    if initial in CLASSES and initial != result.label:
        if not score:
            score = '<h3>Activity assignment</h3>'
        score += (f'<p class="path">Panel {initial} → final {result.label.lower()}</p>'
                  f'<p class="scale-note">{_text(_view_name(result.selected_view))}</p>')
    if not score:
        score = f'<h3>Activity class unresolved</h3><p>{_text(_run_reading(result, demonstration=demonstration))}</p>'
    heading = "h1" if single else "h2"
    png, _, note = _structure(result.smiles)
    structure = _image(png, f"2D structure of {name or result.identifier}", note, lazy=False)
    held_out = ""
    if observed:
        held_out = f"""<aside class="observed">
          <strong>Held-out measurement</strong> · {_text(observed)}
          <p class="scale-note">The candidate’s measurement was withheld during prediction and used afterward to check the result.</p>
        </aside>"""
    destinations = [
        ("interpretations", "Read supporting and opposing evidence", True),
        ("comparison", "Explore a comparison", bool(uses)),
        ("aggregation", "Inspect the final decision", True),
        ("judgments", "Open judgment records", bool(result.judgments or result.calls)),
        ("references", "Browse reference compounds", bool(rows)),
    ]
    links = "".join(f'<a href="#{anchor}-{target}">{text}</a>' for target, text, show in destinations if show)
    return f"""<header class="panel">
  <div class="strip">Prediction overview</div>
  <div class="overview-grid">
    <div>
      <{heading} id="{anchor}-title">{_compound_name(result.identifier, name)}</{heading}>
      {_class_badge(result.label)}
      <div class="stats">{stats_html}</div>
      {assay}{held_out}
    </div>
    <aside class="score-box">{score}<div class="overview-structure">{structure}
      <details><summary>SMILES</summary><code>{_text(result.smiles)}</code></details></div></aside>
  </div>
  <nav class="overview-nav" aria-label="Prediction evidence">{links}</nav>
</header>"""


def _interpretations(anchor, result, rows, names):
    groups = _evidence_groups(result.judgments)
    preferred = result.label if result.label in CLASSES else "Uncertain"
    initial = _initial_label(result)
    revised = result.selected_view != "panel" and initial in CLASSES and initial != result.label
    groups.sort(key=lambda g: (
        not (revised and g[0]["view"] == "panel" and g[0]["label"] == initial),
        g[0]["view"] != result.selected_view,
        g[0]["label"] != preferred,
    ))
    readings = []
    seen = set()
    other_readings = []
    for group in groups:
        vote = group[0]
        label = vote["label"]
        if label == "Uncertain":
            title = "Why the model abstained"
        elif revised and vote["view"] == "panel" and label == initial:
            title = f"Evidence for the initial {label} assignment"
        elif revised and vote["view"] == result.selected_view and label == result.label:
            title = f"Evidence for the final {label} assignment"
        elif result.label in CLASSES and label != result.label:
            title = f"Another judgment favored {label}"
        else:
            title = f"Evidence considered for {label}"
        argument = _interpretation(anchor, group, rows, names, title)
        standpoint = (vote["view"], label)
        if standpoint in seen:
            other_readings.append(argument)
        else:
            readings.append(argument)
            seen.add(standpoint)
    if other_readings:
        readings.append(f'<details class="record"><summary>Other recorded interpretations ({len(other_readings)})'
                        f'</summary>{"".join(other_readings)}</details>')
    introduction = ("These explanations come from the recorded model judgments and can guide a chemical comparison."
                    if readings else "No usable chemical interpretation was recorded for this candidate.")
    return f"""<section class="panel" id="{anchor}-interpretations" aria-labelledby="{anchor}-evidence-title">
  <div class="strip">Interpretation of the final prediction</div>
  <h2 id="{anchor}-evidence-title">Supporting and opposing evidence</h2>
  <p class="scale-note">{introduction}</p>
  {"".join(readings)}
</section>"""


def _weighted_support(weights):
    if not weights or max(weights.values()) <= 0:
        return ""
    ceiling = max(weights.values())
    lines = "".join(
        f'<div class="weights"><strong>{label.capitalize()}</strong>'
        f'<meter class="{label}" aria-label="{label.capitalize()} total weight" '
        f'min="0" max="{ceiling:.17g}" value="{weights[label]:.17g}">{weights[label]:.3f}</meter>'
        f'<span>{weights[label]:.3f}</span></div>'
        for label in CLASSES
    )
    return f"""<h3>Weighted class support</h3>
{lines}<p class="scale-note">Total model vote weight for each class.</p>"""


def _aggregation(anchor, result):
    counts = result.decision.get("counts")
    tally = ""
    if counts:
        outcomes = [("active", "active"), ("inactive", "inactive"), ("uncertain", "abstained"), ("failed", "failed")]
        terms = "".join(f"<li><strong>{counts[key]}</strong> {label}</li>" for key, label in outcomes)
        title = "Pair judgments" if result.selected_view == "pairwise" else "Initial reference-panel judgments"
        description = ("Each judgment compares a selected active/inactive reference pair."
                       if result.selected_view == "pairwise"
                       else "Each initial judgment assesses the candidate against the reference panel.")
        tally = f"""<h3>{title}</h3><p class="scale-note">{description}</p>
<ul class="evidence-counts" aria-label="Judgment counts">{terms}</ul>"""
        if result.selected_view == "pairwise":
            tally += _weighted_support(result.decision.get("weights"))
    follow_up = []
    for item in result.decision.get("focused", []):
        view = item["view"]
        if view == result.selected_view:
            continue
        if item["applied"]:
            role = "Updated the initial class ahead of the final comparison."
        else:
            role = "The final activity class came from another set of judgments."
        follow_up.append(f'<li><strong>{_text(_view_name(view))}</strong> · {role}</li>')
    more = '<ul class="follow-up">' + "".join(follow_up) + '</ul>' if follow_up else ""
    records = _judgment_table(anchor, result.judgments) if result.judgments else ""
    return f"""<section class="panel" id="{anchor}-aggregation" aria-labelledby="{anchor}-aggregation-title">
  <h2 class="strip" id="{anchor}-aggregation-title">Evidence aggregation</h2>
  <div class="aggregation-grid">
    <div>{tally}<p>{_text(_decision_summary(result))}</p>{more}</div>
    <aside class="score-box"><h3>Final activity class</h3>{_class_badge(result.label)}</aside>
  </div>
  {records}
</section>"""


def _references(anchor, rows, uses, names):
    if not rows:
        return ""
    used = [row for position, row in rows.items() if position in uses]
    other = [row for position, row in rows.items() if position not in uses]
    remainder = ""
    if other:
        remainder = f"""<details class="record"><summary>Other available references ({len(other)})</summary>
  {_reference_table(anchor, other, names, uses, diagrams=False)}
</details>"""
    selected = _reference_table(anchor, used, names, uses) if used else ""
    return f"""<section class="panel" id="{anchor}-references" aria-labelledby="{anchor}-references-title">
  <div class="strip">Measured reference compounds</div>
  <h2 id="{anchor}-references-title">Reference records</h2>
  <p class="scale-note">Labels and measurements come from the reference input. Fingerprint similarity describes structural resemblance to the candidate.</p>
  {selected}{remainder}
</section>"""


def _compound_report(anchor, result, name, names, notes, assay, *, single, observed, demonstration):
    selected = [vote for vote in result.judgments if vote["view"] == result.selected_view]
    rows, uses = _reference_records(result, notes)
    overview = _overview(anchor, result, name, rows, uses, assay, single, observed, demonstration)
    evidence = _interpretations(anchor, result, rows, names)
    explorer = _comparison_explorer(anchor, result, name, names, rows, uses, selected)
    aggregation = _aggregation(anchor, result)
    refs = _references(anchor, rows, uses, names)
    audit = _judgments(anchor, result, rows, names)
    return f"""<article class="compound" id="{anchor}" aria-labelledby="{anchor}-title">
  {overview}{evidence}{explorer}{aggregation}{audit}{refs}
</article>"""


def render_molecular_report(results, *, endpoint, run, series="", reference_names=None, query_names=(),
                            reference_notes=None, held_out_measurements=None):
    """Render results offline. Optional held-out observations are display text keyed by query position."""
    results = list(results)
    names = reference_names or {}
    notes = reference_notes or {}
    observations = held_out_measurements or {}
    demonstration = run.get("demonstration", False)
    cutoff = run.get("pchembl_threshold")
    rule = " · Active at or above this value" if run.get("labels_from_pchembl") else ""
    cutoff_html = f'<p>Assay pChEMBL cutoff · {_text(cutoff)}{rule}</p>' if cutoff is not None else ""
    series_html = f'<p>Compound series · {_text(series)}</p>' if series else ""
    assay = f'<div class="assay"><strong>Assay and label definition</strong><p>{_text(endpoint)}</p>{cutoff_html}{series_html}</div>'
    sections = []
    contents = []
    class_links = {label: [] for label in (*CLASSES, "Inconclusive")}
    for index, result in enumerate(results):
        anchor = f"compound-{index + 1}"
        name = query_names[index] if index < len(query_names) else ""
        sections.append(_compound_report(
            anchor, result, name, names, notes, assay, single=len(results) == 1,
            observed=observations.get(index), demonstration=demonstration,
        ))
        if len(results) > 1:
            contents.append(_batch_row(anchor, result, name, demonstration=demonstration))
            label = result.label if result.label in CLASSES else "Inconclusive"
            class_links[label].append(f'<a href="#{anchor}">{_text(name or result.identifier)}</a>')
    navigation = ""
    judgment_heading = (
        "Decision and pair comparisons"
        if any(result.selected_view == "pairwise" for result in results)
        else "Decision and main-panel judgments"
    )
    if len(contents) > 1:
        groups = []
        for label, links in class_links.items():
            if links:
                heading = "Predicted " + label if label in CLASSES else label
                entries = ", ".join(links) if len(contents) <= 12 else str(len(links))
                groups.append(f'<li><strong>{_text(heading)}</strong> · {entries}</li>')
        active = class_links["active"]
        next_assay = ""
        if active and not demonstration:
            candidates = ", ".join(active) if len(active) <= 12 else f"{len(active)} candidates below"
            next_assay = (f'<p class="assay-plan"><strong>Prioritize for measurement</strong> · {candidates}. '
                          'Use the cited structures and measured references to decide what fits your assay budget.</p>')
        title = "Recorded decisions" if demonstration else "Plan the next assay"
        instruction = (
            "Select a candidate to see how the software displays its decision and references."
            if demonstration else
            "Select a candidate to check the measured comparisons and their limitations before allocating an assay slot."
        )
        navigation = f"""<section class="panel batch"><div class="strip">Batch overview</div><h1>{title}</h1>
<ul class="batch-index" aria-label="Batch predictions">{"".join(groups)}</ul>
{next_assay}
<p>{instruction}</p>
<div class="table-scroll" role="region" tabindex="0" aria-label="Candidate decisions">
<table><thead><tr><th scope="col">Candidate</th><th scope="col">{_text(judgment_heading)}</th>
<th scope="col">References shown and cited analogs</th><th scope="col">Model evidence</th>
<th scope="col">Limit of the comparison</th></tr></thead><tbody>{"".join(contents)}</tbody></table></div></section>"""
    mode = "From saved model responses" if run.get("mode") == "replay" else "Live model assessment"
    if demonstration:
        mode = "Software demonstration"
    report_title = "Molecular activity report · demonstration" if demonstration else "Molecular activity report"
    versions = run.get("versions", {})
    build = (f'<p>MolActAgent {_text(versions.get("molactagent"))} · RDKit {_text(versions.get("rdkit"))}</p>'
             if versions else "")
    measurements_credit = ""
    for row in (reference_notes or {}).values():
        if _source_link(row) and urlsplit(str(row["source_url"]).strip()).hostname == "www.ebi.ac.uk":
            if urlsplit(str(row["source_url"]).strip()).path.startswith("/chembl/"):
                measurements_credit = ('<p>ChEMBL reference data · <a href="https://www.ebi.ac.uk/chembl/">EMBL-EBI</a>'
                                       ' · <a href="https://creativecommons.org/licenses/by-sa/3.0/">CC BY-SA 3.0</a></p>')
                break
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{report_title} | MolActAgent</title>
<style>{STYLE}</style></head><body><main>
<header class="masthead"><span>MolActAgent / Molecular activity assessment</span><span>{mode}</span></header>
{navigation}
{"".join(sections) if sections else "<p>No candidates in this run.</p>"}
<details class="run">
  <summary>Run settings</summary>
  <p>Requested model <code>{_text(run.get("model"))}</code> · Comparison method {_text(run.get("profile"))}
    · Temperature {_text(run.get("temperature"))} · Maximum output tokens {_text(run.get("max_tokens"))}</p>
  {build}
</details>
{measurements_credit}
</main>{NAVIGATION}</body></html>
"""
