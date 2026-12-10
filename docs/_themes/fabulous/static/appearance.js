(() => {
  const system = matchMedia("(prefers-color-scheme: dark)");
  const root = document.documentElement;
  let preference;
  try {
    preference = localStorage.getItem("fab-theme");
  } catch {
    // Storage can be disabled by the browser.
  }

  function updateTheme() {
    const dark = preference ? preference === "dark" : system.matches;
    root.dataset.theme = dark ? "dark" : "light";
    document.querySelector(".fab-theme")?.setAttribute("aria-pressed", String(dark));
  }

  updateTheme();
  system.addEventListener("change", updateTheme);

  document.addEventListener("DOMContentLoaded", () => {
    const toggle = document.querySelector(".fab-theme");
    toggle.hidden = false;
    updateTheme();
    toggle.addEventListener("click", () => {
      preference = root.dataset.theme === "dark" ? "light" : "dark";
      try {
        localStorage.setItem("fab-theme", preference);
      } catch {
        // The choice still applies to this page.
      }
      updateTheme();
    });

    const sidebar = document.querySelector(".fab-page:not(.fab-landing) .fab-sidebar details");
    if (sidebar) {
      const wide = matchMedia("(min-width: 54rem)");
      const updateNavigation = () => { sidebar.open = wide.matches; };
      updateNavigation();
      wide.addEventListener("change", updateNavigation);
    }

    const current = document.querySelector('.fab-sidebar li.current > a.current');
    current?.setAttribute("aria-current", "page");

    if (!navigator.clipboard) return;
    for (const block of document.querySelectorAll(
      ".fab-body :is(.highlight-python, .highlight-bash, .cell_input > [class*='highlight-'])"
    )) {
      const source = block.querySelector("pre");
      if (!source) continue;
      const button = document.createElement("button");
      button.type = "button";
      button.className = "fab-copy";
      button.textContent = "Copy code";
      const status = document.createElement("span");
      status.className = "fab-copy-status";
      status.setAttribute("role", "status");
      button.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(source.textContent);
          status.textContent = "Copied";
        } catch {
          status.textContent = "Copy unavailable";
        }
      });
      const controls = document.createElement("div");
      controls.className = "fab-code-controls";
      controls.append(status, button);
      block.prepend(controls);
    }
  });
})();
