# AnyH project page

Source of the project page for *AnyH: One Action-Chunking Policy for Any Execution Horizon*.

```bash
npm ci
npm run dev      # http://localhost:4321/AnyH/
npm run check && npm run build
```

Numbers and text live in `src/data/` (`paper.json`, `results.json`); change them there when the paper changes. Figures are in `public/media/`. Pushing to the `page` branch builds and deploys the site with GitHub Pages.

The layout started from the ORBIA project page. Code: Apache-2.0 (`LICENSE`). Fonts: Mulish and Source Serif 4 under the SIL Open Font License; the licence texts are in `public/fonts/` and `src/assets/`.
