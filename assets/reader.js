// Manuscript reader: the running title in the sticky bar, and sideways scrolling
// for tables and formulas that are wider than the page.
(() => {
  const reader = document.querySelector(".reader");

  // Show the running title only once the paper's own title has scrolled away.
  const bar = document.querySelector(".reader-nav");
  const running = bar.querySelector("p");
  running.toggleAttribute("data-idle", true);
  new IntersectionObserver(
    ([entry]) => {
      const passed = !entry.isIntersecting && entry.boundingClientRect.top < bar.offsetHeight;
      running.toggleAttribute("data-idle", !passed);
    },
    { rootMargin: `-${bar.offsetHeight}px 0px 0px` },
  ).observe(reader.querySelector("h1"));

  // Browsers do not break lines inside math, so give each formula that is too
  // wide its own scroll box. Tables get theirs at build time.
  function boxWideMath() {
    const wide = [...reader.querySelectorAll("math")].filter((math) => {
      if (math.closest(".scroll")) return false;
      const block = math.closest("p, li, h1, h2, h3, h4, figcaption, div, section, main");
      return math.scrollWidth > Math.min(block.clientWidth, math.clientWidth || Infinity);
    });
    for (const math of wide) {
      const box = document.createElement("span");
      box.className = math.getAttribute("display") === "block" ? "scroll scroll-block" : "scroll scroll-inline";
      math.replaceWith(box);
      box.append(math);
      watch(box);
    }
  }

  // Mark the sides that have more to see, and let the keyboard reach the box.
  function mark(box) {
    const rest = box.scrollWidth - box.clientWidth;
    const more = [];
    if (box.scrollLeft > 1) more.push("left");
    if (rest - box.scrollLeft > 1) more.push("right");
    if (more.length) box.dataset.more = more.join(" ");
    else delete box.dataset.more;
    if (rest > 1) box.tabIndex = 0;
    else box.removeAttribute("tabindex");
  }

  const sizes = new ResizeObserver((entries) => entries.forEach((entry) => mark(entry.target)));
  function watch(box) {
    const caption = box.closest("figure")?.querySelector("figcaption")?.textContent.match(/^Table\s\d+/);
    box.role = "group";
    box.ariaLabel = box.querySelector("table") ? (caption?.[0] ?? "Table") : "Formula";
    box.addEventListener("scroll", () => mark(box), { passive: true });
    sizes.observe(box);
  }

  reader.querySelectorAll(".scroll").forEach(watch);
  addEventListener("load", () => document.fonts.ready.then(boxWideMath));
  addEventListener("resize", boxWideMath);
})();
