import { utterance } from "../_lib/fallback.js";

export default { fetch: (req) => (req.method === "POST" ? utterance(req) : new Response("Method Not Allowed", { status: 405 })) };
