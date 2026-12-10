package com.google.android.datatransport;

/** No-op stand-in; see package-info. */
public interface Transformer<T, U> {
    U apply(T input);
}
