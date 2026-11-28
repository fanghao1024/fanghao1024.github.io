const searchDialog = document.getElementById('journal-search');
const searchButton = document.querySelector('.journal-search-button');
const searchInput = document.getElementById('search-input');
const searchStatus = document.getElementById('search-status');
const searchResults = document.getElementById('search-results');

let posts = [];
let searchState = 'idle';

function renderSearch() {
  searchResults.replaceChildren();
  if (searchState === 'loading') {
    searchStatus.textContent = '正在加载文章索引…';
    return;
  }
  if (searchState === 'error') {
    searchStatus.textContent = '暂时无法加载文章索引，请关闭后重试。';
    return;
  }

  const query = searchInput.value.trim().toLowerCase();
  if (!query) {
    searchStatus.textContent = '';
    return;
  }

  const terms = query.split(/\s+/);
  const matches = posts.filter(post => terms.every(term => post.keywords.includes(term)));
  searchStatus.textContent = matches.length ? `找到 ${matches.length} 篇文章` : '没有找到相关文章。';

  for (const post of matches) {
    const item = document.createElement('li');
    const link = document.createElement('a');
    link.href = post.url;
    link.textContent = post.title;
    item.append(link);
    searchResults.append(item);
  }
}

async function loadSearchIndex() {
  searchState = 'loading';
  renderSearch();

  try {
    const response = await fetch(searchDialog.dataset.index);
    if (!response.ok) throw new Error('Unable to load search index');
    const index = await response.json();
    posts = index.map(post => ({
      ...post,
      keywords: [post.title, post.subtitle, post.tags].join(' ').toLowerCase()
    }));
    searchState = 'ready';
  } catch {
    searchState = 'error';
  }
  renderSearch();
}

searchInput.addEventListener('input', renderSearch);
searchInput.addEventListener('keydown', event => {
  if (event.key === 'Escape') {
    event.preventDefault();
    searchDialog.close();
  }
});
searchButton.addEventListener('click', () => {
  searchDialog.showModal();
  if (searchState === 'idle' || searchState === 'error') loadSearchIndex();
});
searchDialog.addEventListener('close', () => searchButton.focus());
searchButton.hidden = false;
