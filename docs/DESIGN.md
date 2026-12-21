# White Space — Frontend Design Specification

## Creative direction

White Space is an editorial knowledge discovery platform. Its visual identity
combines the editorial sophistication of Cosmos, the minimalism of Are.na,
the organic knowledge networks of Obsidian and the spatial exploration of
Nomic Atlas.

The application should feel intellectual, understated, immersive and
intentional. It should not look like a conventional SaaS dashboard or a
generic AI application.

Preserve all existing model functionality, backend logic, datasets and
experimental results.

## Design tokens

```css
:root {
  --canvas: #141513;
  --surface: #1D201C;
  --surface-elevated: #262923;
  --border: #343730;
  --text-primary: #EBE9DF;
  --text-secondary: #B6B9AE;
  --text-muted: #888C83;
  --accent: #D6AD70;
  --shared: #A5BBA0;
  --discovery: #D6AD70;
  --semantic: #8D9DB7;

  --font-display: "Instrument Serif", Georgia, serif;
  --font-body: "Inter", system-ui, sans-serif;

  --radius-small: 4px;
  --radius-medium: 6px;
  --radius-large: 8px;
}
```

Load Instrument Serif and Inter from Google Fonts. The fallbacks above must
keep the page presentable without a network connection.

## Typography

Use Instrument Serif for branding, major page headings, selected article
titles and editorial statements.

Use Inter for navigation, controls, graph labels, descriptions and numerical
results.

Readability comes first. Text must be comfortable to read at 100% browser
zoom on both a laptop and a wide monitor.

- Landing page headline: 64–80px
- Major page headings: 40–48px
- Article inspector title: 30–36px
- Section headings: 18–22px
- Body text: 16px
- Navigation: 14px
- Metadata: 12–13px
- Graph labels: 14–15px on screen at any zoom level

Use uppercase, letter-spaced labels sparingly for section metadata.

## Branding

The product name is "white space." in lowercase serif typography, with the
final period in amber.

Brand tagline: "Discover connections you wouldn't think to search for."

Landing page headline: "There is more / to discover." Set the second line
("to discover.") in italic serif typography.

Landing search subtitle: "Trained on how readers actually move through
Wikipedia."

Navigation labels: "Explore" (the growing-map view), "My notes" (the notes
→ topics view) and "Model Lab". The views each carry a one-line explainer
below the top navigation:

- Explore: "Start with one topic and see where it leads."
- My notes: "Start with your notes and see related topics they don't
  mention yet."

## Application layout

- Full viewport height. The page itself never scrolls.
- Top navigation approximately 56–60px tall.
- Large uninterrupted central graph canvas that fills all remaining space
  and resizes with the window.
- Collapsible right inspector approximately 360px wide.
- No persistent left sidebar.
- Independent scrolling inside the inspector.
- Active navigation indicated by a subtle underline.
- Graph navigation controls (fit to screen, start over, save trail)
  positioned at the bottom-right.
- Compact expandable legend positioned at the bottom-left, collapsed by
  default. It must never cover the graph.
- Curiosity slider and the three recommendation filters in one toolbar.
  Nothing in the toolbar may overlap or wrap.

Fix the graph viewport sizing and centering issue before applying any
styling. The graph must be centred and use most of the canvas after the
first layout and after each expansion.

## Graph styling

Use a warm charcoal canvas with an extremely subtle dotted grid.

Nodes should be small and refined: approximately 4–6px radius for ordinary
nodes, 7–9px for expanded nodes and 10–12px for the initial topic.

Use a thin ring around the selected node. Use a soft, restrained halo only
on Discovery nodes.

Edges should generally be 0.5–1px wide with low opacity. Highlight the
active exploration path with brighter edges.

Recommendation colour encoding:

- Sage green (`--shared`): in both models' top 10.
- Amber (`--discovery`): only in the click-trained model's top 10.
- Slate blue (`--semantic`): only in the text-similarity model's top 10.
- Ivory (`--text-primary`): the initial search topic.

Preserve the positions of existing nodes when expanding branches. Prevent
duplicate nodes, dangling edges, label collisions and unnecessary camera
resets. An edge is visible only when both of its nodes are visible.

Do not fabricate nodes or connections. Every node and edge must come from
application data.

## Article inspector

Use a flat editorial layout, not stacked cards.

Include:

- Small section metadata.
- Article image, optional: a thumbnail fetched in the browser from the
  Wikipedia REST summary endpoint for the selected article only. If it is
  missing or the request fails, show nothing and leave no gap.
- Large serif article title.
- Concise article description.
- Wikipedia source link.
- The recommendation explanation, stating only the two ranks, for example:
  "Text similarity ranks it 21st; the click-trained model ranks it 10th."
- Compact recommendation rows with hairline separators, grouped as Shared,
  Discovery and Text match.
- An "Explore connections" action.

Do not put every recommendation inside its own bordered container.

## Wording rules

- Group names: Shared, Discovery, Text match. Technical names (semantic
  baseline, click-trained model) appear only in tooltips and Model Lab.
- Never claim what readers do for an individual article. A rank difference
  is a model prediction, not an observed click.
- Hit rates are always described as "share that were real reader clicks in
  validation (a lower bound)".

## Landing page

A centred editorial headline, a prominent search input with autocomplete and
a row of example topics as text links. No images on this page.

Keep the technical model explanation secondary to the discovery experience.

## White Space view

A dedicated research collection screen. It opens with a sample collection
("The evolution of jazz", 6 notes) and a secondary "Use my own folder"
option that reveals a path field.

Distinguish existing notes from potential discoveries. Keep the "Save as
note" action. No saved collections.

## Model Lab view

Style this page as an editorial research publication: numbered sections,
serif headlines, understated charts, generous spacing and one plain sentence
of interpretation under each chart.

Show actual experimental results only. Move raw tables into collapsed
"Detailed results" sections.

Do not display graph controls, filters, the legend or the article inspector
on this page.

## Avoid

- Purple or neon gradients.
- Glassmorphism.
- Excessive pill-shaped controls.
- Large glowing nodes.
- Thick graph connections.
- Generic dashboard cards.
- Excessive borders and shadows.
- Oversized legends.
- Unnecessary animations.
- Decorative elements that obscure the data.

## Implementation requirements

Treat this document as the source of truth for styling. Do not introduce
unrelated colours, typography or layout patterns, and do not add features it
does not describe.

Inspect the rendered application at 1440×900 and 1920×1080 at 100% browser
zoom. Correct visual defects before considering the task complete.

Prioritise a coherent visual identity, a readable information hierarchy and
a stable graph over adding new features.