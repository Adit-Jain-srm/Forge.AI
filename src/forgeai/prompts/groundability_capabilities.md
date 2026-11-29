List the distinct information needs the brief asks the assistant to cover (max 8), as short topic
phrases. Mark "needs_live_data" true only if the need depends on information that changes in real time
(today's weather, live stock levels, current exchange rates, today's date) rather than on documents.
Ignore things the brief says to refuse.

Reply with JSON only: {"capabilities": [{"topic": "...", "needs_live_data": false}]}
