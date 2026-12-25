# 3D machine view

`src/scene.js` draws the server on the start page with three.js. `npm run build`
bundles it into `public/scene.js`, which the package ships, so `vap start` needs no
JavaScript toolchain. All other browser scripts are edited directly in `public/`.

Use Node 24 in this directory.

```sh
npm ci
npm test
npm run build
```

Commit `public/scene.js` together with its input; CI rebuilds and compares it.
