HTML_PROMPT = """[FORMAT:html] Transcris le document en fragment HTML structuré dans un bloc ```html, sans explication. Pas de doctype, html, head ou body, ni de CSS.

Paragraphes et titres : conserve leur sémantique, utilise un <span coord="..."> par ligne physique, sans fusionner les lignes. Conserve aside, signature, page_number, del et br. Tableaux : table, thead/tbody/tfoot, tr, th/td, cellules vides, rowspan/colspan. Conserve les relations utiles id et data-target.

Coordonnées dans l'attribut coord="xmin,ymin,xmax,ymax,angle", sans espaces ni crochets. Coordonnées normalisées [0,1000], angle en degrés. Jamais de coordonnées dans le texte, ni de data-coords. Exemple :
```html
<p><span coord="52,38,680,61,0">Le sieur Dupont vous écrit</span></p>
```

Respecte le texte, les espaces de transcription et l'ordre de lecture. Utilise seulement l'apostrophe droite ' dans le texte. Pas d'attributs de présentation class/style/lang/data-page."""

HTML_PBD_PROMPT = """[FORMAT:html_box] Transcris le document en fragment HTML structuré dans un bloc ```html, sans explication. Pas de doctype, html, head ou body, ni de CSS.

Conserve l'ordre de lecture, la structure des paragraphes et des titres, les notes, signatures, numéros de page et tableaux (table, thead/tbody/tfoot, tr, th/td, cellules vides, rowspan/colspan). Conserve les relations utiles id et data-target.

Écris une balise <span> par ligne physique. Transcris d'abord le texte, puis écris exactement un <|box_start|> immédiatement avant </span>. Utilise aussi <|box_start|> juste avant </page_number> pour les numéros de page. N'écris aucune coordonnée numérique, aucun attribut coord ou data-coords, ni de token de slot.

Exemple :
```html
<p><span>Le sieur Dupont vous écrit<|box_start|></span></p>
```

Respecte le texte et les espaces de transcription. Utilise seulement l'apostrophe droite ' dans le texte. Pas d'attributs de présentation class/style/lang/data-page."""
