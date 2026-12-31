from counting import TrafficCounter

def d(tid,y,label="car"):
    return dict(id=tid,label=label,box=(0,y-5,30,y+5))

def test_unique_and_direction():
    c=TrafficCounter(.5,5)
    assert c.update([d(1,20),d(2,80,"bus")],100)=={"car":1,"bus":1}
    c.update([d(1,50),d(2,50,"bus")],100)
    c.update([d(1,80),d(2,20,"bus")],100)
    assert c.unique=={"car":1,"bus":1}
    assert c.crossings=={("car","down"):1,("bus","up"):1}
    c.update([d(1,20),d(2,80,"bus")],100)
    assert sum(c.crossings.values())==2

def test_no_id_is_not_counted_as_track():
    c=TrafficCounter()
    assert c.update([d(None,20)],100)=={"car":1}
    assert not c.unique

def test_label_stability_and_hysteresis():
    c=TrafficCounter(.5,10)
    c.update([d(3,35)],100)
    c.update([d(3,55,"truck")],100)
    assert not c.crossings
    c.update([d(3,75,"truck")],100)
    assert c.crossings=={("car","down"):1}
    assert c.unique=={"car":1}

def test_new_session_reset():
    a=TrafficCounter();b=TrafficCounter()
    a.update([d(1,10)],100)
    assert not b.unique
