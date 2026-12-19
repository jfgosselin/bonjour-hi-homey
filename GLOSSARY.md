# Local voice agent

A voice agent that runs on the owner's Mac, speaks French and English, and is reached from an iPhone. This glossary fixes the words used in its design, benchmarks and plans.

## Language

**Response delay**:
The time from the last moment of the user's speech to the first sound of the agent's answer.
_Avoid_: Latency, lag, response time

**RAM budget**:
The limit on the Mac's working memory during a conversation: total use at most 30 GB with other apps closed, and no growth in swap.
_Avoid_: Memory budget, memory limit

**Short-term memory**:
What the agent knows from the current conversation only.
_Avoid_: Context, history

**Long-term memory**:
Facts about the owner and the content of earlier conversations, kept across conversations.
_Avoid_: Memory (alone), memory store

**Voice**:
A named recording of one speaker in one language, with its transcript, from which the agent's speech in that language is cloned. A voice is never used to speak another language.
_Avoid_: Voice profile, voice model, trained voice

**Mixed speech**:
A sentence mainly in one language that contains words or names from the other, such as "Allume le living room light".
_Avoid_: Code-switching, bilingual speech

**Skill**:
A named ability of the agent in one domain, made of instructions and the actions it may take there. The Homey skill is the first.
_Avoid_: Plugin, integration, bridge

**Streaming recognizer**:
A speech recognizer that takes audio piece by piece while the user speaks, so its text is nearly complete when the speech ends.
_Avoid_: Real-time recognizer, live recognizer
