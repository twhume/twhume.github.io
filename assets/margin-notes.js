// Copies each Markdown footnote ([^1]) into the margin beside its paragraph.
// The stylesheet shows these on wide screens, and the ordinary list on phones.
(function () {
  var text = document.querySelector('.text');
  if (!text) return;
  text.querySelectorAll('a.footnote').forEach(function (ref) {
    var source = document.getElementById(decodeURIComponent(ref.hash.slice(1)));
    if (!source) return;
    var block = ref;
    while (block.parentNode !== text) block = block.parentNode;
    var note = document.createElement('small');
    note.className = 'margin-note small';
    note.innerHTML = ref.textContent + '. ' + Array.from(source.querySelectorAll('p')).map(function (p) { return p.innerHTML; }).join('<br>');
    note.querySelectorAll('.reversefootnote').forEach(function (back) { back.remove(); });
    text.insertBefore(note, block);
  });
  text.classList.add('noted');
})();
