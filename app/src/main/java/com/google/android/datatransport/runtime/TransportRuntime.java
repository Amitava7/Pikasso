package com.google.android.datatransport.runtime;

import android.content.Context;

import com.google.android.datatransport.Event;
import com.google.android.datatransport.Transport;
import com.google.android.datatransport.TransportFactory;

/** No-op stand-in; see the package-info of com.google.android.datatransport. */
public final class TransportRuntime {
    private static final TransportRuntime INSTANCE = new TransportRuntime();

    /** Every transport it hands out drops its events. */
    private static final TransportFactory NO_OP = new TransportFactory() {
        @Override
        public <T> Transport<T> getTransport(String name, Class<T> payloadType,
                com.google.android.datatransport.Encoding payloadEncoding,
                com.google.android.datatransport.Transformer<T, byte[]> payloadTransformer) {
            return (Event<T> event) -> { };
        }
    };

    private TransportRuntime() {
    }

    public static void initialize(Context context) {
        // Nothing to set up: no scheduler, no uploader, no database.
    }

    public static TransportRuntime getInstance() {
        return INSTANCE;
    }

    public TransportFactory newFactory(Destination destination) {
        return NO_OP;
    }
}
