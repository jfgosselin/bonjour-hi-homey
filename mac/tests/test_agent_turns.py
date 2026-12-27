import asyncio

from pipecat.frames.frames import BotStartedSpeakingFrame, InterimTranscriptionFrame, TranscriptionFrame

from agent.turns import StopWordsOrMinWords


def starts_turn(text: str, bot_speaking: bool, interim: bool = True) -> bool:
    async def run():
        started = []
        rule = StopWordsOrMinWords(min_words=3)

        async def on_started(_strategy, _params):
            started.append(True)

        rule.add_event_handler("on_user_turn_started", on_started)
        if bot_speaking:
            await rule.process_frame(BotStartedSpeakingFrame())
        frame = InterimTranscriptionFrame if interim else TranscriptionFrame
        await rule.process_frame(frame(text, "", ""))
        return bool(started)

    return asyncio.run(run())


def test_short_words_do_not_interrupt_the_agent():
    for text in ["ok", "hmm", "d'accord", "oui oui"]:
        assert not starts_turn(text, bot_speaking=True), text


def test_enough_words_interrupt_the_agent():
    assert starts_turn("non pas celle-là", bot_speaking=True)


def test_stop_words_always_interrupt_even_alone():
    for text in ["stop", "Arrête !", "attends", "Wait.", "non, arrête", "STOP"]:
        assert starts_turn(text, bot_speaking=True), text
    assert starts_turn("attends", bot_speaking=True, interim=False)


def test_a_stop_word_inside_another_word_is_not_one():
    assert not starts_turn("stopper", bot_speaking=True)


def test_one_word_starts_a_turn_when_the_agent_is_silent():
    assert starts_turn("ok", bot_speaking=False)


def test_a_stray_word_does_not_cancel_an_answer_being_prepared():
    async def starts(text, after_s=0.0):
        started = []
        rule = StopWordsOrMinWords(min_words=3)

        async def on_started(_strategy, _params):
            started.append(True)

        rule.add_event_handler("on_user_turn_started", on_started)
        await rule.handle_user_turn_stopped()
        rule._answer_due -= after_s
        await rule.process_frame(InterimTranscriptionFrame(text, "", ""))
        return bool(started)

    assert not asyncio.run(starts("Yeah."))
    assert asyncio.run(starts("Stop."))
    assert asyncio.run(starts("no, the living room"))
    assert asyncio.run(starts("Yeah.", after_s=5))  # no answer came: the agent listens as usual


def test_the_agents_own_voice_heard_back_is_not_the_user():
    # live session 2026-12-18: the phone heard the agent and these became user turns
    from agent.turns import Echo
    echo = Echo()
    echo.speaking = True
    echo.add("I have set the shelf lights, sink lights and ceiling lights in the kitchen", 100.0)
    assert echo.is_echo("I have the", 101.0)
    echo.add("I will set the kitchen lights to ten percent now.", 102.0)
    assert echo.is_echo("I hope that the kitchen light.", 103.0)
    # the user's own words still interrupt
    assert not echo.is_echo("Do it one by one, stupid.", 103.0)
    assert not echo.is_echo("Stop, the kitchen lights", 103.0)  # a stop word is never an echo
    # once the agent is silent, the same words are the user's
    echo.speaking, echo.stopped_at = False, 104.0
    assert echo.is_echo("set the kitchen lights", 104.5)
    assert not echo.is_echo("set the kitchen lights", 107.0)


def test_echo_transcripts_are_dropped_before_the_turn_rules():
    from pipecat.frames.frames import BotStoppedSpeakingFrame, TTSTextFrame
    from pipecat.tests.utils import run_test

    from agent.turns import DropEcho, Echo, HeardSpoken
    echo = Echo()
    asyncio.run(run_test(HeardSpoken(echo), frames_to_send=[BotStartedSpeakingFrame(),
                                                             TTSTextFrame("I have set the lights", text_type="word")]))
    assert echo.speaking
    down, _ = asyncio.run(run_test(DropEcho(echo), frames_to_send=[
        InterimTranscriptionFrame("I have the", "u", "t"), TranscriptionFrame("Turn off the oven", "u", "t")]))
    assert [f.text for f in down if isinstance(f, (InterimTranscriptionFrame, TranscriptionFrame))] == ["Turn off the oven"]
    asyncio.run(run_test(HeardSpoken(echo), frames_to_send=[BotStoppedSpeakingFrame()]))
    assert not echo.speaking
