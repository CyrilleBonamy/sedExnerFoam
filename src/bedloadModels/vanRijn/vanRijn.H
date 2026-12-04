/*---------------------------------------------------------------------------*\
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
    Van Rijn (1984), transport stage formulation:
        T   = |shields|/critShields - 1
        qb* = 0.053 T+^2.1 Dstar^-0.3,
        Dstar = dS ((rhoS/rhoF - 1) g/nu^2)^(1/3)
    Coefficients are fixed.

\*---------------------------------------------------------------------------*/
#ifndef vanRijn_H
#define vanRijn_H

#include "bedloadModel.H"

namespace Foam
{
namespace bedloadModels
{

class vanRijn
:
    public bedloadModel
{
protected:

    scalar alpha_;

    scalar aExp_;

    scalar bExp_;

public:

    // Runtime type information
    TypeName("vanRijn");

    //- Construct from components
    vanRijn(const dictionary& dict);


    //- Destructor
    virtual ~vanRijn();


    // Member functions

    //- Compute bedload from Shields and sediment properties
    tmp<areaVectorField> getQb
    (
        const areaVectorField& shields,
        const areaScalarField& critShields,
        const dimensionedScalar& rhoS,
        const dimensionedScalar& rhoF,
        const dimensionedScalar& g,
        const dimensionedScalar& dS,
        const dimensionedScalar& nuF
    ) const;
};

} // End namespace bedloadModels
} // End namespace Foam

#endif
