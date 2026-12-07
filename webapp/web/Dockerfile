# Sign2Say web (Next.js, standalone output). Build context = repository root (for models/model-v10/mediapipe/holistic_landmarker.task).
FROM node:22-alpine AS build
WORKDIR /web
COPY webapp/web/package.json webapp/web/package-lock.json ./
COPY webapp/web/scripts ./scripts
# exactly the lockfile: a package.json / package-lock.json mismatch fails the build here (run `npm install` and commit the lockfile)
RUN npm ci --no-audit --no-fund
COPY webapp/web/ ./
# the exact MediaPipe Holistic model the server and the training data use
COPY models/model-v10/mediapipe/holistic_landmarker.task ./public/models/holistic_landmarker.task
# the 21-point Hand Landmarker the worker uses for the full-frame hand fill (phase 4) and the opt-in hand recovery — without it /models/hand_landmarker.task was a 404
COPY models/model-v10/mediapipe/hand_landmarker.task ./public/models/hand_landmarker.task
RUN node scripts/copy-mediapipe.mjs && npm run build

FROM node:22-alpine
WORKDIR /web
ENV NODE_ENV=production PORT=3000 HOSTNAME=0.0.0.0 NEXT_TELEMETRY_DISABLED=1
# runs as the image's unprivileged "node" user (uid 1000); the app only reads its own files
COPY --from=build --chown=node:node /web/.next/standalone ./
COPY --from=build --chown=node:node /web/.next/static ./.next/static
COPY --from=build --chown=node:node /web/public ./public
USER node
EXPOSE 3000
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --start-interval=2s --retries=3 \
  CMD node -e "fetch('http://127.0.0.1:3000/privacy').then(r=>process.exit(r.ok?0:1),()=>process.exit(1))"
CMD ["node", "server.js"]
