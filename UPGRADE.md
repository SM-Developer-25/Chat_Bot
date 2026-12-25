# Shiyam AI chat update

Based on the public main branch downloaded from SM-Developer-25/Chat_Bot. Keep a backup of local edits. To integrate into the same revision, copy public/index.html and server.js together. The optional tools/check-stream.cjs file adds offline tests.

## Windows setup

Extract the project into a new folder and open a terminal there. Use Node.js 22. Copy your existing private .env into this folder or configure a new one using .env.example. Keep credentials out of Git. Run the following commands.

    npm ci
    node tools/check-stream.cjs
    npm start

Open the local address printed by the server. The Android build uses public/app-config.js for its backend. Deploy your updated backend and check that address before running npx cap sync android and rebuilding.

## Checks before publishing

- Test sign-in, new chat, history, light and dark themes, and a narrow phone screen with the keyboard visible.
- Ask for a long answer with Gemini. Confirm that text appears before completion. Scroll up, stop a reply and regenerate it.
- Check file uploads, deep search, voice, and any other providers you use. Some providers buffer replies. Network time, tools and model generation still affect latency.
- Compare time to the first visible answer on the same provider and prompt over multiple runs.

The offline checks cover script syntax and simulated Gemini responses. Browser layout, real provider calls and Android builds still require testing.
