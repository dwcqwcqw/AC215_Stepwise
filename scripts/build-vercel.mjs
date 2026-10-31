import { mkdir, copyFile } from 'node:fs/promises';
await mkdir('public/static', { recursive: true });
await copyFile('services/web/static/index.html', 'public/index.html');
await copyFile('services/web/static/research.html', 'public/research.html');
await copyFile('services/web/static/research-example.json', 'public/research-example.json');
for (const name of ['app.js', 'progress.js', 'styles.css', 'research.js'])
  await copyFile(`services/web/static/${name}`, `public/static/${name}`);
for (const name of ['favicon.svg', 'favicon.ico', 'apple-touch-icon.png'])
  await copyFile(`services/web/static/${name}`, `public/${name}`);
console.log('Stepwise frontend built from the shared application source.');
