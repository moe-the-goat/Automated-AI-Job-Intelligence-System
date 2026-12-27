"""Exercise first use of the language filter in overlapping worker threads."""
from concurrent.futures import ThreadPoolExecutor, wait
from threading import Event
from unittest.mock import patch


def test_other_workers_never_classify_with_partial_language_profiles():
    from pipeline import core_filter
    if not core_filter._HAS_LANGDETECT:
        return
    import langdetect.detector_factory as factory
    partial, release = Event(), Event()
    original = factory.DetectorFactory.add_profile

    def pause(instance, profile, index, count):
        original(instance, profile, index, count)
        if index == 0:
            partial.set()
            assert release.wait(10)

    body = "Build and maintain Unity services and engineering systems with our team in Ramallah. "*6
    with patch.object(factory,"_factory",None), patch.object(factory.DetectorFactory,"add_profile",pause):
        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(core_filter._is_english_description,body)
            try:
                assert partial.wait(5)
                second = pool.submit(core_filter._is_english_description,body)
                wait([second],timeout=.25)
            finally:
                release.set()
            assert first.result() and second.result()
