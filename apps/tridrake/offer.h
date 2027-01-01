// The user's side of an update (run/update.h): TriDrake asks when it starts and there is a newer version, and --update does it without being asked.
#pragma once

namespace tridrake {

// --update: looks for a newer version and, after a yes, takes it. The program's result.
int update_now();

// At the start, before anything is loaded, and only if somebody sits at a window who can answer. Looks for a newer version for a second and a half at
// most. true: the new version is there, has done the work instead and has ended with this result.
bool offer_update(int& result);

// The new version has loaded the model: what the update has left can go.
void update_works();

} // namespace tridrake
