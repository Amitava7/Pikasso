package com.google.android.datatransport;

/** No-op stand-in; see package-info. Holds the payload and is never sent anywhere. */
public final class Event<T> {
    private final T payload;

    private Event(T payload) {
        this.payload = payload;
    }

    public static <T> Event<T> ofData(T payload) {
        return new Event<>(payload);
    }

    public T getPayload() {
        return payload;
    }
}
