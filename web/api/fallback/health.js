import { health } from "../_lib/fallback.js";

export default { fetch: () => health() };
