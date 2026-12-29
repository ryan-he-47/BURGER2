# Separate continuation after a light palm contact

This follow-up was designed after seeing the smile approach terminate at a palm contact of about 0.118 N. The three first attempts remain the primary results, including every stop. No continuation can replace one of them.

Only a stopped approach with zero ink and a sole collision between the apple and the right palm, peaking at or below 1 N, is eligible. The 1 N ceiling is an engineering choice for this simulator, not a hardware recommendation. Each eligible prefix may have one continuation. The same original actions must reproduce the entire physical prefix, the initial sensor responses, the interruption and the terminal joint state. There is no position edit, automatic backoff, new object placement or new starting grasp.

A fresh Astra session receives the base instruction and a short description of the pause. It must observe the actual paused state, then choose what to do. The original call budget and robot clock continue. During this continuation a light palm contact is reported instead of ending the run. The maximum recorded force for a single contact between the palm and the apple is retained. A value above 1 N, a collision with anything else, or a severe pen event still stops execution. Controls, camera model, mass, friction, finger limits, pen limits and scoring are unchanged.

This measures whether a new instance can continue from a physical interruption. It is a separate two-session observation. It cannot establish that the first session would have recovered on its own. The original failure is retained in the report even if the second instance completes the task.
