// Keep tag links shareable and filter the existing archive without a reload.
const archive = document.querySelector('[data-archive]');
const filters = [...archive.querySelectorAll('[data-tag]')];
const years = [...archive.querySelectorAll('.journal-archive-year')].map(section => ({
  section,
  posts: [...section.querySelectorAll('[data-tags]')].map(item => ({
    item,
    tags: JSON.parse(item.dataset.tags)
  }))
}));
const archiveStatus = archive.querySelector('[data-archive-status]');

function filterArchive() {
  const requestedTag = new URLSearchParams(location.search).get('tag');
  const tag = filters.find(link => link.dataset.tag === requestedTag)?.dataset.tag || '';
  let visiblePosts = 0;

  for (const { section, posts } of years) {
    let hasVisiblePosts = false;
    for (const { item, tags } of posts) {
      const visible = !tag || tags.includes(tag);
      item.hidden = !visible;
      if (visible) {
        hasVisiblePosts = true;
        visiblePosts += 1;
      }
    }
    section.hidden = !hasVisiblePosts;
  }

  for (const link of filters) {
    if (link.dataset.tag === tag) {
      link.setAttribute('aria-current', 'true');
    } else {
      link.removeAttribute('aria-current');
    }
  }
  archiveStatus.textContent = `显示 ${visiblePosts} 篇文章`;
}

for (const link of filters) {
  link.addEventListener('click', event => {
    if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;

    event.preventDefault();
    if (link.href !== location.href) history.pushState(null, '', link.href);
    filterArchive();
  });
}

window.addEventListener('popstate', filterArchive);
filterArchive();
