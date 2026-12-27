// Tabs on the papers index. The URL hash names the open tab, so papers can link back to it.
(() => {
  const tabs = [...document.querySelectorAll("[role=tab]")];

  function open(id) {
    const active = tabs.find((tab) => tab.dataset.tab === id) ?? tabs[0];
    for (const tab of tabs) {
      const selected = tab === active;
      tab.setAttribute("aria-selected", String(selected));
      tab.tabIndex = selected ? 0 : -1;
      document.getElementById(tab.getAttribute("aria-controls")).hidden = !selected;
    }
    return active;
  }

  function choose(tab) {
    open(tab.dataset.tab);
    history.replaceState(null, "", `#${tab.dataset.tab}`);
  }

  const steps = { ArrowLeft: -1, ArrowRight: 1 };
  tabs.forEach((tab, index) => {
    tab.addEventListener("click", () => choose(tab));
    tab.addEventListener("keydown", (event) => {
      let next;
      if (event.key in steps) next = tabs.at((index + steps[event.key]) % tabs.length);
      else if (event.key === "Home") next = tabs[0];
      else if (event.key === "End") next = tabs.at(-1);
      else return;
      event.preventDefault();
      choose(next);
      next.focus();
    });
  });

  const openFromHash = () => open(location.hash.slice(1));
  addEventListener("hashchange", openFromHash);
  openFromHash();
})();
