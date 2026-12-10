/**
 * No-op replacement for Google's DataTransport library.
 *
 * <p>MediaPipe Tasks (used for the second face detector) ships a usage logger
 * that uploads statistics to Google through DataTransport/Clearcut. Pikasso
 * promises that nothing leaves the phone, so app/build.gradle excludes the real
 * library and these classes provide the few entry points MediaPipe calls, each
 * doing nothing. No network code is linked into the app for this path.
 */
package com.google.android.datatransport;
