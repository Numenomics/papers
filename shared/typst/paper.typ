// Shared Typst academic paper template for Numenomics manuscripts.
// Clean single-column preprint layout compatible with NeurIPS / ICML / JMLR / Bayesian Analysis.

#let theorem-counter = counter("theorem")
#let lemma-counter = counter("lemma")
#let proposition-counter = counter("proposition")
#let definition-counter = counter("definition")
#let remark-counter = counter("remark")
#let algorithm-counter = counter("algorithm")

// Typst's HTML export drops block and text styling, so each statement gets a class there
// and assets/papers.css sets it.
#let _html-box(class, label, body) = html.elem("div", attrs: (class: class))[
  #html.elem("strong", attrs: (class: "box-label"), label) #body
]

#let _env-box(kind, ctr, title: none, body, accent: rgb("#1f3a5f"), bg: rgb("#f7f9fc")) = {
  ctr.step()
  context if target() == "html" {
    _html-box("statement", [#kind #ctr.display()#if title != none [ (#title)].], body)
  } else {
    block(
      width: 100%,
      inset: (x: 10pt, y: 8pt),
      radius: 3pt,
      fill: bg,
      stroke: (left: 2.5pt + accent),
      breakable: true,
      [
        #text(weight: "bold", fill: accent)[#kind #context ctr.display()]#if title != none [ #text(weight: "bold")[(#title)]]. #body
      ],
    )
  }
}

#let theorem(title: none, body) = _env-box("Theorem", theorem-counter, title: title, body)
#let lemma(title: none, body) = _env-box("Lemma", lemma-counter, title: title, body, accent: rgb("#2c5282"))
#let proposition(title: none, body) = _env-box("Proposition", proposition-counter, title: title, body, accent: rgb("#2b6cb0"))
#let definition(title: none, body) = _env-box("Definition", definition-counter, title: title, body, accent: rgb("#2f6f4e"), bg: rgb("#f6fbf8"))
#let remark(title: none, body) = _env-box("Remark", remark-counter, title: title, body, accent: rgb("#555555"), bg: rgb("#fafafa"))

#let proof(body) = block(
  width: 100%,
  inset: (top: 2pt, bottom: 6pt),
  breakable: true,
  [
    #emph[Proof.] #body #context if target() == "html" [~] else { h(1fr) } $square$
  ],
)

#let algorithm(title: none, body) = {
  algorithm-counter.step()
  context if target() == "html" {
    _html-box("algorithm", [Algorithm #algorithm-counter.display()#if title != none [: #title]], body)
  } else {
    block(
      width: 100%,
      inset: (x: 10pt, y: 8pt),
      stroke: (top: 1.2pt + black, bottom: 1.2pt + black),
      breakable: true,
      [
        #text(weight: "bold")[Algorithm #context algorithm-counter.display():] #if title != none [#title]
        #v(4pt)
        #line(length: 100%, stroke: 0.5pt + luma(160))
        #v(4pt)
        #set par(leading: 0.55em)
        #body
      ],
    )
  }
}

// The site build passes the version when it compiles the PDF, for example --input version=v2.
#let _paper-version = sys.inputs.at("version", default: none)

#let paper(
  title: "",
  subtitle: none,
  authors: (),
  venue: "Working Preprint",
  date: datetime.today().display("[month repr:long] [day], [year]"),
  abstract: [],
  keywords: (),
  bib-path: "references.bib",
  body,
) = {
  set document(
    title: title,
    author: authors.map(a => a.name),
    description: if _paper-version != none [Version #_paper-version, #datetime.today().display()],
  )
  set page(
    paper: "us-letter",
    margin: (x: 1.0in, y: 0.95in),
    numbering: "1",
    header: context {
      if counter(page).get().first() > 1 {
        set text(size: 8.5pt, fill: luma(110))
        grid(
          columns: (1fr, auto),
          align(left)[#title],
          align(right)[#venue],
        )
        v(-2pt)
        line(length: 100%, stroke: 0.4pt + luma(200))
      }
    },
  )

  set text(
    font: ("New Computer Modern", "Libertinus Serif"),
    size: 10pt,
    lang: "en",
  )
  set par(justify: true, leading: 0.62em, spacing: 0.85em)
  set heading(numbering: "1.1")
  set math.equation(numbering: "(1)")

  show heading.where(level: 1): it => {
    v(10pt, weak: true)
    text(size: 12pt, weight: "bold")[#it]
    v(4pt, weak: true)
  }
  show heading.where(level: 2): it => {
    v(8pt, weak: true)
    text(size: 10.5pt, weight: "bold")[#it]
    v(3pt, weak: true)
  }
  show heading.where(level: 3): it => {
    v(6pt, weak: true)
    text(size: 10pt, weight: "bold", style: "italic")[#it]
    v(2pt, weak: true)
  }

  show figure.caption: it => {
    set text(size: 9pt)
    it
  }

  // Typst 0.15 HTML export ignores align(...) and grid(...) wrappers; preserve body content when exporting HTML.
  show align: it => context if target() == "html" { it.body } else { it }
  show grid: it => context if target() == "html" { it.children.map(cell => cell.body).join() } else { it }

  context if target() == "html" {
    html.elem("header", attrs: (class: "paper-header"))[
      #html.elem("p", attrs: (class: "paper-venue"))[#venue, #date]
      #html.elem("h1", attrs: (class: "paper-title"))[#title]
      #if subtitle != none {
        html.elem("p", attrs: (class: "paper-subtitle"))[#subtitle]
      }
      #if authors.len() > 0 {
        html.elem("p", attrs: (class: "paper-authors"))[
          #authors.map(a => {
            let parts = (a.name,)
            if "affiliation" in a and a.affiliation != "" { parts.push(a.affiliation) }
            if "email" in a and a.email != "" { parts.push(a.email) }
            parts.join(", ")
          }).join(" · ")
        ]
      }
    ]
    html.elem("section", attrs: (class: "paper-abstract"))[
      #html.elem("h2")[Abstract]
      #abstract
      #if keywords.len() > 0 {
        html.elem("p", attrs: (class: "paper-keywords"))[*Keywords:* #keywords.join(", ")]
      }
    ]
  } else {
    // Title block
    align(center)[
      #text(size: 9pt, fill: luma(100), tracking: 0.08em)[#upper(venue) #h(8pt) $dot$ #h(8pt) #date#if _paper-version != none [ #h(8pt) $dot$ #h(8pt) #_paper-version]]
      #v(6pt)
      #line(length: 100%, stroke: 1.5pt + black)
      #v(8pt)
      #text(size: 16pt, weight: "bold", hyphenate: false)[#par(justify: false)[#title]]
      #if subtitle != none {
        v(4pt)
        text(size: 11pt, style: "italic", fill: luma(60), hyphenate: false)[#par(justify: false)[#subtitle]]
      }
      #v(8pt)
      #line(length: 100%, stroke: 0.6pt + black)
      #v(10pt)
      #grid(
        columns: calc.min(authors.len(), 3),
        column-gutter: 18pt,
        row-gutter: 8pt,
        ..authors.map(a => align(center)[
          #text(weight: "bold", size: 10pt)[#a.name]
          #if "affiliation" in a and a.affiliation != "" [\ #text(size: 8.8pt, fill: luma(80))[#a.affiliation]]
          #if "email" in a and a.email != "" [\ #text(size: 8.2pt, font: "DejaVu Sans Mono", fill: luma(90))[#a.email]]
        ])
      )
    ]

    v(10pt)

    // Abstract
    block(
      width: 100%,
      inset: (x: 16pt, y: 10pt),
      fill: rgb("#f8f9fa"),
      radius: 3pt,
      [
        #align(center)[#text(weight: "bold", size: 9.5pt)[Abstract]]
        #v(3pt)
        #set text(size: 9.3pt)
        #abstract
        #if keywords.len() > 0 {
          v(5pt)
          text(size: 8.8pt)[*Keywords:* #keywords.join(", ")]
        }
      ],
    )

    v(10pt)
  }

  body

  if bib-path != none {
    v(12pt)
    bibliography(bib-path, title: "References", style: "ieee")
  }
}
