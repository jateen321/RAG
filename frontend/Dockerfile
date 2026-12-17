FROM node:22-alpine AS build

WORKDIR /app
COPY package.json package-lock.json* ./
RUN npm ci
COPY . .
ARG NEXT_PUBLIC_RAG_API_URL
ARG NEXT_PUBLIC_FIREBASE_API_KEY
ARG NEXT_PUBLIC_FIREBASE_AUTH_DOMAIN
ARG NEXT_PUBLIC_FIREBASE_PROJECT_ID
ARG NEXT_PUBLIC_FIREBASE_STORAGE_BUCKET
ARG NEXT_PUBLIC_FIREBASE_MESSAGING_SENDER_ID
ARG NEXT_PUBLIC_FIREBASE_APP_ID
ENV NEXT_PUBLIC_RAG_API_URL=$NEXT_PUBLIC_RAG_API_URL \
    NEXT_PUBLIC_FIREBASE_API_KEY=$NEXT_PUBLIC_FIREBASE_API_KEY \
    NEXT_PUBLIC_FIREBASE_AUTH_DOMAIN=$NEXT_PUBLIC_FIREBASE_AUTH_DOMAIN \
    NEXT_PUBLIC_FIREBASE_PROJECT_ID=$NEXT_PUBLIC_FIREBASE_PROJECT_ID \
    NEXT_PUBLIC_FIREBASE_STORAGE_BUCKET=$NEXT_PUBLIC_FIREBASE_STORAGE_BUCKET \
    NEXT_PUBLIC_FIREBASE_MESSAGING_SENDER_ID=$NEXT_PUBLIC_FIREBASE_MESSAGING_SENDER_ID \
    NEXT_PUBLIC_FIREBASE_APP_ID=$NEXT_PUBLIC_FIREBASE_APP_ID
RUN npm run build

FROM node:22-alpine AS runtime
WORKDIR /app
ENV NODE_ENV=production
# Runtime needs only dist/ plus vinext's production server and its required
# peers (vite, react, react-dom): the vinext CLI imports vite on startup and the
# prod server imports react. Copying the whole build stage instead shipped ~1 GB
# of build tooling (Wrangler/workerd, Next's SWC binaries, TypeScript, ...).
COPY --from=build /app/node_modules/vinext/package.json /tmp/vinext.json
RUN echo '{"type":"module","private":true}' > package.json \
    && npm install --no-save --no-audit --no-fund \
        "vinext@$(node -p "require('/tmp/vinext.json').version")" \
    && npm cache clean --force \
    && rm /tmp/vinext.json
COPY --from=build /app/dist ./dist
EXPOSE 3000
CMD ["node_modules/.bin/vinext", "start", "--port", "3000"]
