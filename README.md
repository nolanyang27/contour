# Contour

A pronunciation coach that shows what your mouth is doing.

Say a vowel into your microphone. Contour estimates the shape of your mouth from the sound, draws it live inside a 3D head, and tells you what to change to reach the vowel you were aiming for. Everything runs in the browser, and no audio leaves your device.

## Run it

```
npm start     # serves web/ on http://localhost:8000
npm test      # needs Node 20 or newer
```

There is no build step. The full write-up of the model and its results is on its way.

## Credits

- Recordings: [Speech Commands](https://arxiv.org/abs/1804.03209), Pete Warden, CC BY 4.0
- Vowel measurements: [Hillenbrand et al., 1995](https://doi.org/10.1121/1.411872)
- Head and teeth: [GNM Head](https://github.com/google/GNM) by Google, Apache License 2.0, reshaped (licence in `licences/`)
- [three.js](https://threejs.org), MIT, and the [Geist](https://vercel.com/font) typeface, SIL Open Font License

Built for FRONTIER//26. Code under the MIT licence.
