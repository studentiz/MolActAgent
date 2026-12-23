"""Styles and local navigation shared by the sections of a molecular report."""

STYLE = """
:root {
  color-scheme: light;
  --ink: #171717;
  --muted: #4e555b;
  --border: #c6cbd0;
  --strip: #d7e8f7;
  --soft-blue: #eef5f8;
  --active-ink: #00653b;
  --active-bg: #e7f3e8;
  --inactive-ink: #93461e;
  --inactive-bg: #f9eadd;
  --panel-padding: clamp(1rem, 3vw, 1.5rem);
}
* { box-sizing: border-box; }
[hidden] { display: none !important; }
body { margin: 0; background: #fff; color: var(--ink); font: 16px/1.52 Arial, Helvetica, sans-serif; }
main { width: min(100%, 1140px); margin: auto; padding: 1.5rem clamp(.75rem, 3vw, 1.5rem) 2.75rem; }
h1, h2, h3, h4, h5 { line-height: 1.23; overflow-wrap: anywhere; }
h1 { font-size: 1.65rem; margin: 0 0 .6rem; }
h2 { font-size: 1.38rem; margin: 0 0 .8rem; }
h3 { font-size: 1.07rem; margin: 1rem 0 .35rem; }
h4, h5 { font-size: 1rem; margin: 0 0 .35rem; }
p { margin: .45rem 0; }
code { font-size: .88em; overflow-wrap: anywhere; }
a { color: #184f69; text-underline-offset: .18em; overflow-wrap: anywhere; }
a:hover { color: #112f41; }
:focus-visible { outline: 2px solid #184f69; outline-offset: 3px; }
[id] { scroll-margin-top: .8rem; }
tr:target, dl:target, li:target { background: var(--soft-blue); }
.masthead { display: flex; justify-content: space-between; gap: .25rem 1rem; flex-wrap: wrap;
  color: var(--muted); border-bottom: 2px solid #252525; padding: 0 0 .55rem; font-size: .88rem; }
.panel { margin: 1rem 0; padding: var(--panel-padding); border: 1px solid #8b959d; min-width: 0; }
.strip { margin: calc(-1 * var(--panel-padding)) calc(-1 * var(--panel-padding)) var(--panel-padding);
  padding: .65rem var(--panel-padding); font-size: .92rem; font-weight: bold; background: var(--strip); }
.compound { margin: 1.4rem 0 2.5rem; }
.compound h1 small, .compound h2 small, .structure strong small { font-size: .82rem; font-weight: normal;
  color: var(--muted); display: inline; margin-inline-start: .15rem; }
.overview-grid, .aggregation-grid { display: grid; gap: 1.2rem; align-items: start;
  grid-template-columns: minmax(0, 1fr) minmax(14rem, .54fr); }
.overview-grid > *, .aggregation-grid > * { min-width: 0; }
.score-box { background: #f3f4f5; padding: .9rem 1rem; }
.score-box h3, .aggregation-grid h3 { margin-top: 0; }
.score { display: block; font-size: 1.62rem; font-weight: bold; font-variant-numeric: tabular-nums; }
.overview-structure { margin-top: .5rem; }
.overview-structure img { display: block; width: min(100%, 340px); height: auto; }
.overview-nav { display: flex; gap: .5rem 1.25rem; flex-wrap: wrap; padding-top: .85rem;
  margin-top: .85rem; border-top: 1px solid var(--border); font-size: .91rem; }
.stats { display: flex; flex-wrap: wrap; gap: .7rem 1.45rem; margin: 1rem 0; }
.stat { min-width: 6.25rem; max-width: 9.5rem; }
.stat strong { display: block; font-size: 1.23rem; font-variant-numeric: tabular-nums; }
.stat span, .scale-note, .source, .ref-links { color: var(--muted); font-size: .88rem; }
.status { display: inline-block; padding: .24rem .66rem; font-size: .93rem; background: #e8edf0; }
.status.active, .structure.active .role { color: var(--active-ink); }
.status.active { background: var(--active-bg); }
.status.inactive, .structure.inactive .role { color: var(--inactive-ink); }
.status.inactive { background: var(--inactive-bg); }
.path { font-weight: bold; font-size: 1.02rem; }
.assay { margin-top: .75rem; padding-inline-start: .75rem; border-inline-start: 3px solid #a9c4d9; }
.assay p { white-space: pre-line; overflow-wrap: anywhere; }
.assay, .observed { font-size: .91rem; }
.observed { padding: .65rem .75rem; margin-top: .85rem; background: var(--soft-blue); }
.evidence-counts, .batch-index { display: flex; flex-wrap: wrap; gap: .35rem .9rem;
  padding: 0; margin: .6rem 0; list-style: none; }
.evidence-counts strong, table { font-variant-numeric: tabular-nums; }
.argument { border-top: 1px solid var(--border); padding: .85rem 0 .65rem; margin: .6rem 0 0; }
.interpretation { display: grid; grid-template-columns: minmax(0, 1.18fr) minmax(0, 1fr);
  gap: .65rem 1rem; align-items: start; }
.interpretation p, .recorded-rationale p, .evidence dd, .judgment-summary { white-space: pre-line; overflow-wrap: anywhere; }
.counter { padding: .7rem .85rem; background: #f8f4ed; }
.source { margin-top: .45rem; }
.control { display: flex; gap: .45rem .85rem; align-items: baseline; flex-wrap: wrap; margin: .65rem 0; }
.control label { font-weight: bold; }
.control select { max-width: 100%; min-height: 36px; padding: .28rem .5rem;
  font: inherit; border: 1px solid #7b8790; background: #fff; color: inherit; }
.structures { display: grid; grid-template-columns: repeat(var(--columns, 2), minmax(0, 1fr)); gap: .8rem;
  margin: .8rem 0; align-items: stretch; }
.structure { min-width: 0; margin: 0; padding: .7rem .8rem; background: #f5f7f8;
  border: 1px solid #d5dce0; border-inline-start: 3px solid #8ca5b6; }
.structure.active { border-inline-start-color: #55a868; background: #f3f8f2; }
.structure.inactive { border-inline-start-color: #e8903e; background: #fcf7f3; }
.structure figcaption { overflow-wrap: anywhere; }
.structure .role, .structure-meta { display: block; font-size: .84rem; }
.structure .role { margin-bottom: .25rem; font-weight: bold; }
.structure img { display: block; width: min(100%, 340px); height: auto; margin: .45rem auto; background: white; }
.structure-meta span { display: block; }
.structure-meta details { margin-top: .35rem; }
.structure-meta summary { font-weight: normal; }
.diagram-note, .diagram-missing { display: block; font-size: .84rem; color: var(--muted); }
.bond-note { background: #fff7e2; padding: .55rem .8rem; }
.table-scroll { overflow-x: auto; margin-top: .55rem; }
table { border-collapse: collapse; width: 100%; font-size: .92rem; text-align: left; }
th, td { padding: .55rem .7rem; border-bottom: 1px solid var(--border);
  text-align: left; vertical-align: top; overflow-wrap: anywhere; }
thead th { background: var(--soft-blue); }
td small, th small { display: block; font-weight: normal; color: var(--muted); }
.table-structure { min-width: 9rem; }
.table-structure img { display: block; width: 10rem; max-width: 100%; height: auto; }
.record, .judgment { padding-block: .65rem; border-top: 1px solid var(--border); }
.record { margin-top: .65rem; }
details.reference-list > summary { margin-block: .2rem .55rem; }
summary { cursor: pointer; font-weight: bold; }
summary:hover { color: #184f69; }
.evidence { margin: .45rem 0 0; }
.evidence dt { font-weight: bold; }
.evidence dd { margin: .2rem 0 .65rem; }
.follow-up { margin: .6rem 0; }
.weights { display: grid; grid-template-columns: minmax(4rem, auto) 1fr 4.8rem;
  gap: .5rem .65rem; align-items: center; max-width: 30rem; }
.weights meter { width: 100%; height: 1.05rem; }
.weights meter.active { accent-color: #3b8b51; }
.weights meter.inactive { accent-color: #d47627; }
.weights span:last-child { text-align: end; }
.batch table { min-width: 42rem; }
.batch .status { white-space: nowrap; }
.assay-plan { padding: .6rem .75rem; background: var(--active-bg); }
.run { margin-top: 1rem; color: var(--muted); font-size: .9rem; }
@media (max-width: 45rem) {
  .overview-grid, .aggregation-grid, .interpretation { grid-template-columns: minmax(0, 1fr); }
  .overview-structure img { width: min(100%, 280px); }
  .structures { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .structures .candidate-with-pair { grid-column: 1 / -1; }
}
@media (max-width: 32rem) {
  .structures { grid-template-columns: minmax(0, 1fr); }
  .stats { gap: .55rem 1.1rem; }
  th, td { padding-inline: .44rem; }
}
@media print {
  main { max-width: none; padding: 0; }
  .overview-nav, .control { display: none; }
  .structures, .counter, h2, h3 { break-inside: avoid; }
}
"""


NAVIGATION = """
<script>
for (const select of document.querySelectorAll("[data-comparison-select]")) {
  const choices = document.getElementById(select.getAttribute("aria-controls"));
  const showComparison = () => {
    for (const choice of choices.children) choice.hidden = choice.id !== select.value;
  };
  select.addEventListener("change", showComparison);
  showComparison();
}

function revealRecord() {
  const target = document.getElementById(location.hash.slice(1));
  if (!target) return;
  for (let element = target.parentElement; element; element = element.parentElement) {
    if (element.tagName === "DETAILS") element.open = true;
  }
  target.scrollIntoView({block: "nearest"});
}
addEventListener("hashchange", revealRecord);
document.addEventListener("click", event => {
  const link = event.target.closest("a[href^='#']");
  if (link && link.hash === location.hash) revealRecord();
});
if (location.hash) revealRecord();
</script>
"""
