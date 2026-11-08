document.addEventListener("DOMContentLoaded", () => {
  const navButtons = Array.from(document.querySelectorAll("[data-task]"));
  const views = Array.from(document.querySelectorAll("[data-view]"));

  function activateTask(taskName) {
    navButtons.forEach((button) => {
      const active = button.dataset.task === taskName;
      button.classList.toggle("active", active);
      button.setAttribute("aria-current", active ? "page" : "false");
    });
    views.forEach((view) => {
      view.classList.toggle("is-hidden", view.dataset.view !== taskName);
    });
    const url = new URL(window.location.href);
    url.hash = taskName;
    window.history.replaceState({}, "", url);
  }

  navButtons.forEach((button) => {
    button.addEventListener("click", () => activateTask(button.dataset.task));
  });

  const taskFromHash = window.location.hash.slice(1);
  if (taskFromHash && document.querySelector(`[data-view="${taskFromHash}"]`)) {
    activateTask(taskFromHash);
  }
});