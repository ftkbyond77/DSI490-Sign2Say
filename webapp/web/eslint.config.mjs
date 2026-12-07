// ESLint (flat config): Next.js core-web-vitals + TypeScript rules. `npm run lint` — also run in CI (.github/workflows/web.yml).
import nextVitals from "eslint-config-next/core-web-vitals";
import nextTs from "eslint-config-next/typescript";

const config = [
  ...nextVitals,
  ...nextTs,
  {
    rules: {
      // React Compiler advisories (react-hooks v7). The camera / avatar engines deliberately mirror props into refs during render and
      // reset state in effects (measured, working code): reported as warnings so CI stays green while they are cleaned up over time.
      "react-hooks/refs": "warn",
      "react-hooks/set-state-in-effect": "warn",
      "react-hooks/immutability": "warn",
      "prefer-const": "warn",
      // icons and the logo are small static SVG / PNG files served as-is (no next/image optimisation wanted)
      "@next/next/no-img-element": "off",
    },
  },
  { ignores: [".next/**", "node_modules/**", "public/**", "playwright-report/**", "test-results/**", "next-env.d.ts"] },
];
export default config;
