import { speak } from "../_lib/fallback.js";

export default { fetch: (req) => (req.method === "POST" ? speak(req) : new Response("Method Not Allowed", { status: 405 })) };
