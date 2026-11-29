# ThaiSLM web (Next.js, standalone output). Build context = repository root (for models/model-v10/mediapipe/holistic_landmarker.task).
FROM node:22-alpine AS build
WORKDIR /web
COPY webapp/web/package.json webapp/web/package-lock.json* ./
COPY webapp/web/scripts ./scripts
RUN npm ci || npm install
COPY webapp/web/ ./
# the exact MediaPipe Holistic model the server and the training data use
COPY models/model-v10/mediapipe/holistic_landmarker.task ./public/models/holistic_landmarker.task
# the 21-point Hand Landmarker the worker uses for the full-frame hand fill (phase 4) and the opt-in hand recovery — without it /models/hand_landmarker.task was a 404
COPY models/model-v10/mediapipe/hand_landmarker.task ./public/models/hand_landmarker.task
RUN node scripts/copy-mediapipe.mjs && npm run build

FROM node:22-alpine
WORKDIR /web
ENV NODE_ENV=production PORT=3000 HOSTNAME=0.0.0.0
COPY --from=build /web/.next/standalone ./
COPY --from=build /web/.next/static ./.next/static
COPY --from=build /web/public ./public
EXPOSE 3000
CMD ["node", "server.js"]
