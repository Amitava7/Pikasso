package com.google.android.datatransport;

/** No-op stand-in; see package-info. */
public interface Transport<T> {
    /** Drops the event. */
    void send(Event<T> event);
}
