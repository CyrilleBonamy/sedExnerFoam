/*---------------------------------------------------------------------------* \
Copyright (C) 2022 Matthias Renaud, Cyrille Bonamy, Julien Chauchat
                   and contributors

License
    This file is part of sedExnerFoam.

    sedExnerFoam is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    sedExnerFoam is distributed in the hope that it will be useful, but WITHOUT
    ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
    FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
    for more details.

    You should have received a copy of the GNU General Public License
    along with sedExnerFoam.  If not, see <http://www.gnu.org/licenses/>.

Description
    Bedload balance on the horizontally projected faMesh: computes the
    projected bedload flux through every edge, phiqbProj = (qb + qav) & Le,
    and accumulates its divergence into dVsed (volume per unit time, m3/s,
    before division by the projected face area in exnerEqn.H).

    Edge values: qbScheme  = upwind (default) | centered
                 qavScheme = centered (default) | upwind
    Orientation: projected Le points from the owner face to the neighbour
    face, so phiqbProj > 0 means sediment leaving the owner face.
    Boundary edges use the boundary value of qb/qav.
    With rigidBed on, the flux leaving a face with no sediment left
    (HsedBed <= 1e-6 m) is set to zero.

    Must be called after bedShearStress.H (which resets dVsed) and
    bedload.H. Resets phiqbProj itself.

    Known limitations:
    - processor edges use the neighbour value only (processor faPatchField
      holds the neighbour face values): not conservative in parallel;
    - the reset of phiqbProj discards the avalanche flux added on edges by
      sedimAvalanche.H when onEdge is on.

\*---------------------------------------------------------------------------*/

// Access to shear stress induced bedload and avalanche related bedload
areaVectorField& qb = qbPtr.ref();
areaVectorField& qav = qavPtr.ref();

// project qb/qav on horizontal plane
vectorField qbProj = meshProj.project(qb);
vectorField qavProj = meshProj.project(qav);

// projected bedload flux through projected faMesh edges
scalarField& phiqbProj = phiqbProjPtr.ref();

// Initialize to zero (CRITICAL!)
phiqbProj = Zero;

// projected edge centers coordinates
const vectorField& xEdgesProj = meshProj.edgeCentres();
// projected face centers coordinates
const vectorField& xFacesProj = meshProj.areaCentres();
// projected edge vectors, pointing from owner to neighbour face
const vectorField& LeProj = meshProj.Le();
// face owner list
const labelList& owner = meshProj.edgeOwner();
// face neighbour list
const labelList& neighbour = meshProj.edgeNeighbour();

// === INTERNAL EDGES ===
if (qbScheme == "centered")
{
    for (label edgei = 0; edgei < meshProj.nInternalEdges(); edgei++)
    {
        scalar distOwner = Foam::mag(xFacesProj[owner[edgei]] -
xEdgesProj[edgei]);
        scalar distNeighbour = Foam::mag(xFacesProj[neighbour[edgei]] -
xEdgesProj[edgei]);
        vector qbEdgei = (distNeighbour * qbProj[owner[edgei]] + distOwner *
qbProj[neighbour[edgei]]) / (distOwner + distNeighbour);

        vector qavEdgei = qavProj[owner[edgei]];
        if (qavScheme == "centered")
        {
            qavEdgei = (distNeighbour * qavProj[owner[edgei]] + distOwner *
qavProj[neighbour[edgei]]) / (distOwner + distNeighbour);
        }
        else if (qavScheme == "upwind")
        {
            if ((qavEdgei & LeProj[edgei]) >= scalar(0.0))
            {
                qavEdgei = qavProj[owner[edgei]];
            }
            else
            {
                qavEdgei = qavProj[neighbour[edgei]];
            }
        }

        phiqbProj[edgei] = (qbEdgei + qavEdgei) & LeProj[edgei];
    }
}
else if (qbScheme == "upwind")
{
    for (label edgei = 0; edgei < meshProj.nInternalEdges(); edgei++)
    {
        vector qbEdgei = qbProj[owner[edgei]];
        if ((qbEdgei & LeProj[edgei]) >= scalar(0.0))
        {
            qbEdgei = qbProj[owner[edgei]];
        }
        else
        {
            qbEdgei = qbProj[neighbour[edgei]];
        }
        vector qavEdgei = qavProj[owner[edgei]];
        if (qavScheme == "centered")
        {
            scalar distOwner = Foam::mag(xFacesProj[owner[edgei]] -
xEdgesProj[edgei]);
            scalar distNeighbour = Foam::mag(xFacesProj[neighbour[edgei]] -
xEdgesProj[edgei]);
            qavEdgei = (distNeighbour * qavProj[owner[edgei]] + distOwner *
qavProj[neighbour[edgei]]) / (distOwner + distNeighbour);
        }
        else if (qavScheme == "upwind")
        {
            if ((qavEdgei & LeProj[edgei]) >= scalar(0.0))
            {
                qavEdgei = qavProj[owner[edgei]];
            }
            else
            {
                qavEdgei = qavProj[neighbour[edgei]];
            }
        }

        phiqbProj[edgei] = (qbEdgei + qavEdgei) & LeProj[edgei];
    }
}

// === BOUNDARY EDGES (CRITICAL FOR MASS CONSERVATION!) ===
forAll(aMesh.boundary(), patchi)
{
    const faPatchField<vector>& QbBound = qb.boundaryField()[patchi];
    const faPatchField<vector>& QavBound = qav.boundaryField()[patchi];

    if (aMesh.boundary()[patchi].type() != "empty")
    {
        label edgei = aMesh.boundary()[patchi].start();
        forAll(aMesh.boundary()[patchi], patchEdgei)
        {
            const vector edgeLeProj =
meshProj.project(aMesh.Le().boundaryField()[patchi][patchEdgei]);

            vector qbEdgei = meshProj.project(QbBound[patchEdgei]);
            vector qavEdgei = meshProj.project(QavBound[patchEdgei]);

            if (qavScheme == "upwind")
            {
                if ((qavEdgei & edgeLeProj) >= scalar(0.0))
                {
                    qavEdgei = meshProj.project(QavBound[patchEdgei]);
                }
                else
                {
                    qavEdgei = meshProj.project(qav[owner[edgei]]);
                }
            }

            phiqbProj[edgei] = (qbEdgei + qavEdgei) & edgeLeProj;
            edgei++;
        }
    }
}

// === APPLY RIGID BED CONSTRAINT (careful with threshold!) ===
if (bed.rigidBed())
{
    areaScalarField& HsedBed = HsedBedPtr.ref();
    for (label edgei = 0; edgei < meshProj.nEdges(); edgei++)
    {
        if (phiqbProj[edgei] > 0)  // Flux sortant
        {
            if (HsedBed[owner[edgei]] <= 1e-6)
            {
                phiqbProj[edgei] = 0;
            }
        }
        else if
        (
            edgei < meshProj.nInternalEdges()
         && phiqbProj[edgei] < 0
        )  // Flux entrant from an internal neighbour
        {
            if (HsedBed[neighbour[edgei]] <= 1e-6)
            {
                phiqbProj[edgei] = 0;
            }
        }
    }
}

// === CONSERVATIVE UPDATE OF dVsed ===
// Internal edges: flux from owner to neighbour
for (label edgei = 0; edgei < meshProj.nInternalEdges(); edgei++)
{
    dVsed[owner[edgei]] -= phiqbProj[edgei];
    dVsed[neighbour[edgei]] += phiqbProj[edgei];
}

// Boundary edges: flux out of domain (owner is always the internal face)
for (label edgei = meshProj.nInternalEdges(); edgei < meshProj.nEdges();
edgei++)
{
    dVsed[owner[edgei]] -= phiqbProj[edgei];
}
