"""Writes cut.aaf with pyaaf2 1.7.1: python3 cut_aaf.py cut.aaf"""

import sys

import aaf2

RATE = 24


def media(f, name, frames, start):
    """A master clip of a file cut from a tape that starts at a timecode."""
    tape = f.create.SourceMob()
    tape.name = name.upper() + "_TAPE"
    tape.descriptor = f.create.TapeDescriptor()
    slot = tape.create_timeline_slot(RATE)
    slot.segment = f.create.SourceClip(length=10 * frames, media_kind="picture")
    clock = tape.create_timeline_slot(RATE)
    clock.segment = f.create.Timecode(RATE, drop=False)
    clock.segment.length = 10 * frames
    clock.segment.start = start
    f.content.mobs.append(tape)

    file = f.create.SourceMob()
    file.name = name
    file.descriptor = f.create.CDCIDescriptor()
    file.descriptor["SampleRate"].value = RATE
    file.descriptor["Length"].value = frames
    file.descriptor["StoredWidth"].value = 1920
    file.descriptor["StoredHeight"].value = 1080
    file.descriptor["ComponentWidth"].value = 10
    file.descriptor["HorizontalSubsampling"].value = 2
    file.descriptor["VideoLineMap"].value = [0, 0]
    file.descriptor["ImageAspectRatio"].value = "16/9"
    file.descriptor["FrameLayout"].value = "FullFrame"
    place = f.create.NetworkLocator()
    place["URLString"].value = "file:///media/My%20Disk/" + name + ".mov"
    file.descriptor["Locator"].append(place)
    slot = file.create_timeline_slot(RATE)
    slot.segment = tape.create_source_clip(slot_id=1, start=48, length=frames, media_kind="picture")
    f.content.mobs.append(file)

    master = f.create.MasterMob(name)
    slot = master.create_timeline_slot(RATE)
    slot.segment = file.create_source_clip(slot_id=1, start=0, length=frames, media_kind="picture")
    f.content.mobs.append(master)
    return master


def main(path):
    with aaf2.open(path, "w") as f:
        dissolve = f.create.OperationDef("0c3bea40-fc05-11d2-8a29-0050040ef7d2", "Dissolve")
        dissolve.media_kind = "picture"
        dissolve["NumberInputs"].value = 2
        speed = f.create.OperationDef("9d2ea890-0968-11d3-8a38-0050040ef7d2", "Speed")
        speed.media_kind = "picture"
        speed["NumberInputs"].value = 1
        ratio = f.create.ParameterDef(
            "72559a80-24d7-11d3-8a50-0050040ef7d2", "SpeedRatio", "", f.metadict.lookup_typedef("Rational")
        )
        f.dictionary.register_def(dissolve)
        f.dictionary.register_def(speed)
        f.dictionary.register_def(ratio)
        one = media(f, "one", 400, 86400)
        two = media(f, "two", 400, 172800)

        def clip(m, start, length):
            return m.create_source_clip(slot_id=1, start=start, length=length, media_kind="picture")

        def track(kind):
            slot = edit.create_timeline_slot(RATE)
            slot.segment = f.create.Sequence(media_kind=kind)
            return slot.segment

        edit = f.create.CompositionMob("Cut")
        f.content.mobs.append(edit)
        low = track("picture")
        # 0 to 110, of which the last 20 dissolve into the next.
        low.components.append(clip(one, 10, 110))
        fade = f.create.Transition("picture", 20)
        fade["CutPoint"].value = 10
        fade["OperationGroup"].value = f.create.OperationGroup(dissolve, 20)
        low.components.append(fade)
        # 90 to 150
        low.components.append(clip(two, 100, 60))
        gap = f.create.Filler("picture", 10)
        low.components.append(gap)
        # 160 to 180 at twice the speed, 180 to 200 backwards.
        for r in ["2/1", "-1/1"]:
            fast = f.create.OperationGroup(speed, 20)
            fast.media_kind = "picture"
            fast.parameters.append(f.create.ConstantValue(ratio, aaf2.rational.AAFRational(r)))
            fast.segments.append(clip(one, 200, 40))
            low.components.append(fast)
        high = track("picture")
        high.components.append(f.create.Filler("picture", 30))
        high.components.append(clip(two, 0, 10))
        sound = track("sound")
        sound.components.append(one.create_source_clip(slot_id=1, start=0, length=5, media_kind="sound"))


main(sys.argv[1])
