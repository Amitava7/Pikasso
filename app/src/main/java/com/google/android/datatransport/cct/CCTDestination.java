package com.google.android.datatransport.cct;

import com.google.android.datatransport.runtime.Destination;

/** No-op stand-in; see the package-info of com.google.android.datatransport. */
public final class CCTDestination implements Destination {
    public static final CCTDestination INSTANCE = new CCTDestination();
    public static final CCTDestination LEGACY_INSTANCE = INSTANCE;

    private CCTDestination() {
    }
}
